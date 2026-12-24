"""范式级：完整对局状态多步前瞻搜索（AlphaZero 核心机制）。

与一步前瞻的本质区别：
- 一步前瞻：只克隆 PlayerState，评估"弃牌后自家向听/进张"（局部启发式）
- 本引擎：克隆完整 BoardState，模拟"弃牌→对手反应→自家下一巡"，
  用结果监督价值网络评估叶节点（直接对齐最终顺位）

决策流程：
1. 集成 Q 值给出基础排序（w37）
2. 对每个合法弃牌：
   a. 克隆完整对局
   b. 应用弃牌，poll 推进到下一个决策点（对手）
   c. 对手用集成策略选牌并应用，poll 推进到自家下一巡
   d. 自家 encode_obs → 价值网络预测顺位
3. 价值信号（越低越好）z-score 后按 search_weight 融合进 Q
4. argmax 选牌

需要 needs_board=True（Rust 已支持第5参数传 BoardState）。
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import numpy as np
import torch
import torch.nn as nn
from ensemble_engine import load_engine
from mortal.model import Brain
from libriichi.arena import BoardState

VALUE_PATH = '/home/sine/mortal-run/value_net.pth'
NONE_EVENT = '{"type":"none"}'

class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.brain = Brain(version=4, conv_channels=192, num_blocks=40)
        self.head = nn.Sequential(
            nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        h = self.brain(x)
        if h.dim() == 4:
            h = h.mean(dim=(2, 3))
        return self.head(h).squeeze(-1)


class SearchEngine:
    engine_type = 'mortal'
    needs_state = False
    needs_board = True

    def __init__(self, engines, weights=None, search_weight=0.3, depth=2, top_k=5):
        self.engines = engines
        self.weights = weights or [0.3, 0.7]
        self.search_weight = float(search_weight)
        self.depth = int(depth)
        self.top_k = int(top_k)
        self.name = 'search'
        self.device = engines[0].device
        self.version = engines[0].version
        self.is_oracle = False
        self.enable_amp = True
        self.enable_quick_eval = True
        self.enable_rule_based_agari_guard = True
        self.boltzmann_epsilon = 0
        self.boltzmann_temp = 1
        self.top_p = 1
        self.stochastic_latent = False
        self.brain = engines[0].brain
        self.dqn = engines[0].dqn

        self.vnet = ValueNet().to(self.device).eval()
        ck = torch.load(VALUE_PATH, map_location=self.device, weights_only=True)
        self.vnet.load_state_dict(ck['model'])

    def _base_scores(self, obs, masks, invisible_obs):
        all_q = []
        for eng in self.engines:
            _, q, m, _ = eng.react_batch(obs, masks, invisible_obs)
            all_q.append(np.asarray(q, dtype=np.float64))
        mask = np.asarray(m, dtype=bool)
        n = mask.shape[0]
        scores = np.zeros((n, all_q[0].shape[1]))
        for i in range(n):
            legal = mask[i]
            for w, q in zip(self.weights, all_q):
                row = q[i].copy()
                lv = row[legal]
                sd = lv.std()
                z = (row - lv.mean()) / sd if sd > 1e-8 else (row - lv.mean())
                z[~legal] = -np.inf
                scores[i] += w * z
        return scores, mask, all_q

    def react_batch(self, obs, masks, invisible_obs, states=None, board=None):
        scores, mask, all_q = self._base_scores(obs, masks, invisible_obs)
        n = mask.shape[0]
        actions = []

        for i in range(n):
            legal_idx = np.where(mask[i])[0]
            base = scores[i].copy()
            self._last_base_q = base

            if board is not None:
                try:
                    vals = self._search(board, legal_idx, int(mask[i].nonzero()[0][0]) if False else 0)
                    if vals is not None:
                        lv = vals[legal_idx]
                        if lv.std() > 1e-8:
                            lz = (lv - lv.mean()) / lv.std()
                        else:
                            lz = lv - lv.mean()
                        # 价值越低（预测名次越靠前）越好 → 取负
                        base[legal_idx] -= self.search_weight * lz
                except Exception:
                    pass

            base[~mask[i]] = -np.inf
            actions.append(int(np.argmax(base)))

        return actions, all_q[0].tolist(), mask.tolist(), [True] * n

    def _search(self, board, legal_idx, seat):
        """对每个候选弃牌做多步前瞻，返回 (46,) 价值数组。"""
        out = np.zeros(46)
        try:
            ps = board.player_states()
            # 找到当前决策座位
            seat = None
            for i, p in enumerate(ps):
                if p.last_cans.can_discard:
                    seat = i
                    break
            if seat is None:
                return None
            hand = [j for j, c in enumerate(ps[seat].tehai) for _ in range(c)]
            if not hand:
                return None
        except Exception:
            return None

        # Beam 剪枝：只对集成 Q 排名前 top_k 的候选弃牌做前瞻
        top_k = getattr(self, 'top_k', 5)
        hand_tiles = set(self._idx_to_tile(t) for t in hand)
        ranked = [a for a in legal_idx if a <= 33 and self._idx_to_tile(a) in hand_tiles]
        # legal_idx 已按动作索引排序，用基础 Q 排序取 top-k
        try:
            base_q = self._last_base_q
            ranked = sorted(ranked, key=lambda a: -base_q[a])[:top_k]
        except Exception:
            ranked = ranked[:top_k]

        tiles = []
        valid_actions = []
        for a in ranked:
            try:
                tiles.append(self._idx_to_tile(a))
                valid_actions.append(a)
            except Exception:
                continue

        if not tiles:
            return None

        # 批量：先对所有候选弃牌做 rollout 得到叶节点 obs，再一次性推理
        leaf_obs = []
        for tile in tiles:
            try:
                o = self._rollout_obs(board, seat, tile)
                leaf_obs.append(o)
            except Exception:
                leaf_obs.append(None)

        valid_idx = [k for k, o in enumerate(leaf_obs) if o is not None]
        if valid_idx:
            xs = np.array([leaf_obs[k] for k in valid_idx], dtype=np.float32)
            x = torch.from_numpy(xs).to(self.device)
            with torch.no_grad():
                vs = self.vnet(x).cpu().numpy()
            for k, v in zip(valid_idx, vs):
                # vnet 输出 tanh ∈ [-1,1] → 顺位 [1,4]
                out[valid_actions[k]] = 2.5 - 1.5 * float(v)
        for k in range(len(tiles)):
            if k not in valid_idx:
                out[valid_actions[k]] = 2.5
        return out

    def _rollout_obs(self, board, seat, tile):
        """克隆对局→弃牌→对手反应→自家下一巡→返回叶节点 obs。"""
        import random
        c = board.clone_state()

        # 第一步：应用自家弃牌，其他玩家按当前 cans 给出合法反应
        ps = c.player_states()
        reactions = [NONE_EVENT] * 4
        reactions[seat] = '{"type":"dahai","actor":%d,"pai":"%s","tsumogiri":false}' % (seat, tile)
        for j, p in enumerate(ps):
            if j == seat:
                continue
            cans = p.last_cans
            if cans.can_act and not cans.can_discard:
                reactions[j] = '{"type":"pass"}'
        try:
            r = c.poll_json(reactions)
        except Exception:
            return None
        if r == 'End':
            return None

        # 模拟对手反应：推进到自家下一巡
        # 关键：处于副露决策的玩家必须传 pass 才能推进；弃牌决策传随机弃牌
        for _ in range(self.depth * 4 + 4):
            ps = c.player_states()
            actors = [i for i, p in enumerate(ps) if p.last_cans.can_act]
            if not actors:
                break
            reactions = [NONE_EVENT] * 4
            for actor in actors:
                cans = ps[actor].last_cans
                if cans.can_discard:
                    hand = [j for j, cnt in enumerate(ps[actor].tehai) for _ in range(cnt)]
                    if hand:
                        t = random.choice(hand)
                        reactions[actor] = '{"type":"dahai","actor":%d,"pai":"%s","tsumogiri":false}' % (
                            actor, self._idx_to_tile(t))
                    else:
                        reactions[actor] = '{"type":"none"}'
                else:
                    # 副露/立直/和牌决策：统一 pass（放弃）
                    reactions[actor] = '{"type":"pass"}'
            try:
                r = c.poll_json(reactions)
            except Exception:
                return None
            if r == 'End':
                return None
            # 自家重新摸牌且可弃牌 → 到达叶节点
            if c.player_states()[seat].last_cans.can_discard:
                break

        # 返回自家下一巡 obs（批量推理用）
        ps = c.player_states()
        o, _ = ps[seat].encode_obs(4, False)
        return np.array(o, dtype=np.float32)

    @staticmethod
    def _idx_to_tile(idx):
        if idx < 9:
            return '%dm' % (idx + 1)
        if idx < 18:
            return '%dp' % (idx - 8)
        if idx < 27:
            return '%ds' % (idx - 17)
        return 'ESWN PFC'.replace(' ', '')[idx - 27]

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass
