"""方案B：测试时计算扩展 —— 集成权重扰动投票引擎。

核心思路：
  已确认 w37(0.3/0.7) 是集成权重峰值，但单次固定权重对局面敏感。
  推理时对集成权重做随机扰动（在峰值邻域采样 K 组），每组权重得到一个
  argmax 决策，再按多数投票选出最终动作。这用推理算力换取决策鲁棒性，
  不修改任何模型权重，也不改变训练流程。

  当 n_votes=1 且 sigma=0 时退化为普通 w37 集成（用于对照）。

用法：见 eval_vote.py
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import numpy as np
from ensemble_engine import load_engine, EnsembleEngine


class VoteEngine:
    engine_type = 'mortal'

    def __init__(self, engines, weights=None, sigma=0.15, n_votes=16, seed=0,
                 mode='weight'):
        """
        engines: list[MortalEngine]
        weights: 基准权重，默认 [0.3, 0.7]
        sigma:   权重扰动标准差（相对基准权重的比例）
        n_votes: 投票次数（测试时计算量）
        mode:    'weight' 权重扰动投票 / 'qnoise' Q值扰动投票
        """
        self.engines = engines
        self.base_w = np.asarray(weights or [0.3 / 1.0, 0.7 / 1.0], dtype=np.float64)
        self.base_w = self.base_w / self.base_w.sum()
        self.sigma = float(sigma)
        self.n_votes = int(n_votes)
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.name = 'vote'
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

    def _collect_q(self, obs, masks, invisible_obs):
        all_q = []
        for eng in self.engines:
            _, q, m, _ = eng.react_batch(obs, masks, invisible_obs)
            all_q.append(np.asarray(q, dtype=np.float64))
        return all_q, np.asarray(m, dtype=bool)

    def react_batch(self, obs, masks, invisible_obs):
        all_q, mask = self._collect_q(obs, masks, invisible_obs)
        n = mask.shape[0]
        actions = []
        for i in range(n):
            legal = np.where(mask[i])[0]
            rows = [q[i] for q in all_q]  # list of arrays, each len=46

            if self.mode == 'weight':
                # 每组扰动权重 -> 加权 z-score -> argmax
                votes = np.zeros(len(legal))
                for _ in range(self.n_votes):
                    w = self.rng.normal(self.base_w, self.sigma * self.base_w)
                    w = np.clip(w, 0, None)
                    if w.sum() <= 0:
                        w = self.base_w.copy()
                    w = w / w.sum()
                    score = np.zeros(len(legal))
                    for wi, row in zip(w, rows):
                        lv = row[legal]
                        sd = lv.std()
                        z = (lv - lv.mean()) / sd if sd > 1e-8 else (lv - lv.mean())
                        score += wi * z
                    votes[np.argmax(score)] += 1
            else:  # qnoise: 固定基准权重，对融合Q加噪声
                lv_list = []
                for row in rows:
                    lv = row[legal]
                    sd = lv.std()
                    lv_list.append((lv - lv.mean()) / sd if sd > 1e-8 else (lv - lv.mean()))
                base = sum(wi * lv for wi, lv in zip(self.base_w, lv_list))
                votes = np.zeros(len(legal))
                for _ in range(self.n_votes):
                    noisy = base + self.rng.normal(0, self.sigma, size=len(base))
                    votes[np.argmax(noisy)] += 1

            actions.append(int(legal[np.argmax(votes)]))
        return actions, all_q[0].tolist(), mask.tolist(), [True] * n

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass
