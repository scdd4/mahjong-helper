"""新范式：学习式价值前瞻引擎。

与旧 MCTS 的本质区别：
- 旧 MCTS：用手工信号（向听数/进张数）评估候选弃牌 —— 弱、与最终胜负弱相关
- 本引擎：用结果监督训练的价值网络 V(obs)→预测最终顺位，评估"弃牌后局面"
  价值网络从 10000 个真实决策点学到顺位信号，与最终胜负直接对齐

决策流程：
1. 集成 Q 值给出基础排序（w37）
2. 对每个合法弃牌，克隆状态→应用→编码 obs→价值网络预测顺位
3. 价值信号（越低越好）z-score 后按 value_weight 融合进 Q
4. argmax 选牌

需要 needs_state=True（Rust 已支持）。
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import numpy as np
import torch
import torch.nn as nn
from ensemble_engine import load_engine
from mortal.model import Brain

VALUE_PATH = '/home/sine/mortal-run/value_net.pth'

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

class ValueEngine:
    engine_type = 'mortal'
    needs_state = True

    def __init__(self, engines, weights=None, value_weight=0.3):
        self.engines = engines
        self.weights = weights or [0.3, 0.7]
        self.value_weight = float(value_weight)
        self.name = 'value'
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

    def react_batch(self, obs, masks, invisible_obs, states=None):
        scores, mask, all_q = self._base_scores(obs, masks, invisible_obs)
        n = mask.shape[0]
        actions = []

        for i in range(n):
            legal_idx = np.where(mask[i])[0]
            base = scores[i].copy()

            if states is not None and i < len(states) and states[i] is not None:
                st = states[i]
                try:
                    vals = self._value_lookahead(st, legal_idx)
                    if vals is not None:
                        lv = vals[legal_idx]
                        if lv.std() > 1e-8:
                            lz = (lv - lv.mean()) / lv.std()
                        else:
                            lz = lv - lv.mean()
                        # 价值越低（预测名次越靠前）越好 → 取负
                        base[legal_idx] -= self.value_weight * lz
                except Exception:
                    pass

            base[~mask[i]] = -np.inf
            actions.append(int(np.argmax(base)))

        return actions, all_q[0].tolist(), mask.tolist(), [True] * n

    def _value_lookahead(self, state, legal_idx):
        """对每个候选弃牌，克隆→应用→价值网络评估。"""
        out = np.zeros(46)
        try:
            cans = state.last_cans()
            if not getattr(cans, 'can_discard', False):
                return None
        except Exception:
            return None

        tiles = []
        valid_actions = []
        for a in legal_idx:
            if a > 33:
                continue
            try:
                tile = self._idx_to_tile(a)
                clone = state.clone_state()
                ev = '{"type":"dahai","actor":%d,"pai":"%s","tsumogiri":false}' % (
                    state.player_id, tile)
                clone.update(ev)
                o, _ = clone.encode_obs(4, False)
                tiles.append(o)
                valid_actions.append(a)
            except Exception:
                continue

        if not tiles:
            return None

        x = torch.from_numpy(np.array(tiles, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            v = self.vnet(x).cpu().numpy()
        for a, val in zip(valid_actions, v):
            out[a] = float(val)
        return out

    @staticmethod
    def _idx_to_tile(idx):
        if idx < 27:
            n = idx % 9 + 1
            return f"{n}{'mps'[idx // 9]}"
        return f"{idx - 26}z"

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass
