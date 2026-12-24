"""方案A：一步前瞻搜索引擎（MCTS-lite）。

核心思路：
  Mortal 是纯前向 DQN，无搜索。本引擎在每个决策点：
  1. 拿到当前游戏状态克隆（由改造后的 libriichi 通过 react_batch 第4参数传入）
  2. 对每个合法候选动作，克隆状态并应用该动作
  3. 用集成 Q 值评估"动作后局面"的下一巡最优价值
  4. 将前瞻价值与当前 Q 融合，重新排序选牌

  由于完整一圈模拟复杂，先用"弃牌后自家向听/进张"作为前瞻信号，
  这是可离线验证的最小可行版本。

  需要 needs_state=True，且 libriichi 已重编译支持第4参数。
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import numpy as np
from ensemble_engine import load_engine, EnsembleEngine


class MCTSEngine:
    engine_type = 'mortal'
    needs_state = True  # 触发 Rust 传 state_clones

    def __init__(self, engines, weights=None, lookahead_weight=0.3, mode='shanten'):
        self.engines = engines
        self.weights = weights or [0.3, 0.7]
        self.lookahead_weight = float(lookahead_weight)
        self.mode = mode
        self.name = 'mcts'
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
        self.ens = EnsembleEngine(engines, mode='mean', weights=self.weights)

    def _base_scores(self, obs, masks, invisible_obs):
        """返回 (n, 46) 的集成 z-score 矩阵。"""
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
                    # 前瞻信号：对每个候选弃牌，克隆状态并应用，评估向听/进张
                    look = self._lookahead(st, legal_idx)
                    if look is not None:
                        # look 是 (46,) 数组，合法动作上有值
                        lv = look[legal_idx]
                        if lv.std() > 1e-8:
                            lz = (lv - lv.mean()) / lv.std()
                        else:
                            lz = lv - lv.mean()
                        base[legal_idx] += self.lookahead_weight * lz
                except Exception:
                    pass  # 前瞻失败时退回基础决策

            base[~mask[i]] = -np.inf
            actions.append(int(np.argmax(base)))

        return actions, all_q[0].tolist(), mask.tolist(), [True] * n

    def _lookahead(self, state, legal_idx):
        """对每个候选弃牌，克隆状态→应用→计算向听/进张信号。"""
        out = np.zeros(46)
        try:
            cans = state.last_cans()
            if not getattr(cans, 'can_discard', False):
                return None
        except Exception:
            return None

        for a in legal_idx:
            if a > 33:  # 非弃牌动作跳过前瞻
                continue
            try:
                clone = state.clone_state()
                # 构造 dahai 事件：字牌需转换
                tile = self._idx_to_tile(a)
                ev = '{"type":"dahai","actor":%d,"pai":"%s","tsumogiri":false}' % (
                    state.player_id, tile)
                clone.update(ev)
                # 向听数（越小越好）→ 取负作为收益
                sh = clone.shanten
                # 进张数：waits 是 bool 列表（属性）
                waits = clone.waits
                ukeire = int(np.sum(np.asarray(waits, dtype=bool))) if waits is not None else 0
                out[a] = -float(sh) * 10.0 + float(ukeire) * 0.1
            except Exception:
                continue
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
