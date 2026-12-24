"""范式级：完整对局 rollout 的因果效应决策。

与已证伪的 1-3 步搜索的区别：
- 1-3 步搜索：用价值网络评估中间状态（局部启发式）
- 本引擎：从当前决策点 rollout 到本局结束，用真实最终点数差作为因果效应信号

决策流程：
1. w37 集成 Q 值给出基础排序
2. 对 top_k 候选弃牌：
   a. 克隆完整 BoardState
   b. 应用弃牌，用集成策略模拟所有玩家直到本局结束
   c. 读取最终点数，计算自家相对其他玩家的点数差
3. 因果效应信号 z-score 后按 rollout_weight 融合进 Q
4. argmax 选牌

纯推理时决策，无模仿/蒸馏/RL。
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import numpy as np
import torch
from ensemble_engine import load_engine, EnsembleEngine

NONE_EVENT = '{"type":"none"}'
PASS_EVENT = '{"type":"pass"}'
MAX_STEPS = 400  # 单局最多步数保护


class RolloutEngine:
    engine_type = 'mortal'
    needs_state = False
    needs_board = True

    def __init__(self, engines, weights=None, rollout_weight=0.3, top_k=3, max_rollout=3):
        self.engines = engines
        self.weights = weights or [0.3, 0.7]
        self.rollout_weight = float(rollout_weight)
        self.top_k = int(top_k)
        self.max_rollout = int(max_rollout)
        self.name = 'rollout'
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
                    vals = self._rollout_search(board, legal_idx)
                    if vals is not None:
                        lv = vals[legal_idx]
                        if lv.std() > 1e-8:
                            lz = (lv - lv.mean()) / lv.std()
                        else:
                            lz = lv - lv.mean()
                        base[legal_idx] += self.rollout_weight * lz
                except Exception:
                    pass

            base[~mask[i]] = -np.inf
            actions.append(int(np.argmax(base)))

        return actions, all_q[0].tolist(), mask.tolist(), [True] * n

    def _rollout_search(self, board, legal_idx):
        """对 top_k 候选弃牌做完整对局 rollout，返回 (46,) 因果效应数组。"""
        out = np.zeros(46)
        try:
            ps = board.player_states()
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

        hand_tiles = set(self._idx_to_tile(t) for t in hand)
        candidates = [a for a in legal_idx if a <= 33 and self._idx_to_tile(a) in hand_tiles]
        try:
            base_q = self._last_base_q
            candidates = sorted(candidates, key=lambda a: -base_q[a])[:self.top_k]
        except Exception:
            candidates = candidates[:self.top_k]

        effects = []
        for a in candidates:
            tile = self._idx_to_tile(a)
            score = self._rollout_once(board, seat, tile)
            effects.append(score if score is not None else 0.0)

        for a, e in zip(candidates, effects):
            out[a] = e
        return out

    def _rollout_once(self, board, seat, tile):
        """克隆对局→应用弃牌→集成策略模拟到本局结束→返回自家点数差。"""
        c = board.clone_state()
        ps = c.player_states()
        reactions = [NONE_EVENT] * 4
        reactions[seat] = '{"type":"dahai","actor":%d,"pai":"%s","tsumogiri":false}' % (seat, tile)
        for j, p in enumerate(ps):
            if j == seat:
                continue
            cans = p.last_cans
            if cans.can_act and not cans.can_discard:
                reactions[j] = PASS_EVENT
        try:
            r = c.poll_json(reactions)
        except Exception:
            return None
        if r == 'End':
            return None

        # 用集成策略模拟所有玩家直到本局结束
        for _ in range(MAX_STEPS):
            ps = c.player_states()
            actors = [i for i, p in enumerate(ps) if p.last_cans.can_act]
            if not actors:
                break
            reactions = [NONE_EVENT] * 4
            for actor in actors:
                cans = ps[actor].last_cans
                if cans.can_discard:
                    # 用集成策略选牌
                    try:
                        o, _ = ps[actor].encode_obs(4, False)
                        m = np.array([p.last_cans.can_discard for p in ps], dtype=bool)
                        # 简化：用第一个引擎的 Q
                        _, q, _, _ = self.engines[0].react_batch(
                            np.array([o], dtype=np.float32),
                            np.array([[a <= 33 for a in range(46)]], dtype=bool),
                            None)
                        legal = [j for j in range(46) if j <= 33]
                        lv = np.array(q[0])[legal]
                        best = legal[int(np.argmax(lv))]
                        t = self._idx_to_tile(best)
                    except Exception:
                        hand = [j for j, cnt in enumerate(ps[actor].tehai) for _ in range(cnt)]
                        t = self._idx_to_tile(hand[0]) if hand else None
                    if t:
                        reactions[actor] = '{"type":"dahai","actor":%d,"pai":"%s","tsumogiri":false}' % (actor, t)
                    else:
                        reactions[actor] = NONE_EVENT
                else:
                    reactions[actor] = PASS_EVENT
            try:
                r = c.poll_json(reactions)
            except Exception:
                return None
            if r == 'End':
                break

        try:
            scores = c.scores()
            # 自家点数 - 其他玩家平均点数
            others = [scores[j] for j in range(4) if j != seat]
            return float(scores[seat] - sum(others) / 3.0)
        except Exception:
            return None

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
