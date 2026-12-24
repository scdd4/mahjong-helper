"""方案C：置信度加权集成（动态权重）。

核心思路：
  固定权重 0.3/0.7 假设两个模型在所有局面贡献相同，但实际每个模型对
  不同局面的"把握程度"不同。用 Q 值分布的锐度（合法动作 Q 的方差/熵）
  作为置信度代理：某模型在当前局面 Q 分布越尖锐（越有把握），赋予越高权重。

  这是测试时动态路由（mixture-of-experts 的推理时版本），不改任何权重。

  三种置信度度量：
  - 'std':   Q 标准差（越大越有把握）
  - 'gap':   最高Q与次高Q之差（越大越有把握）
  - 'entropy': Q softmax 熵的负值（越小越有把握）

用法：见 eval_conf.py
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import numpy as np
from ensemble_engine import load_engine


class ConfEngine:
    engine_type = 'mortal'

    def __init__(self, engines, weights=None, metric='gap', temperature=1.0,
                 power=1.0, floor=0.1):
        """
        engines: list[MortalEngine]
        weights: 基准权重（置信度相同时的回退），默认 [0.3, 0.7]
        metric:  'std' / 'gap' / 'entropy'
        temperature: 置信度 softmax 温度（越小越偏向最自信模型）
        power:   置信度放大指数
        floor:   最小权重下限（防止某个模型被完全忽略）
        """
        self.engines = engines
        self.base_w = np.asarray(weights or [0.3, 0.7], dtype=np.float64)
        self.base_w = self.base_w / self.base_w.sum()
        self.metric = metric
        self.temperature = float(temperature)
        self.power = float(power)
        self.floor = float(floor)
        self.name = 'conf'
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

    def _confidence(self, row, legal):
        """计算单个模型在当前局面的置信度。"""
        lv = row[legal]
        if self.metric == 'std':
            return float(lv.std())
        elif self.metric == 'gap':
            s = np.sort(lv)
            return float(s[-1] - s[-2]) if len(s) >= 2 else 0.0
        else:  # entropy
            p = np.exp((lv - lv.max()) / max(self.temperature, 1e-6))
            p = p / p.sum()
            h = -np.sum(p * np.log(p + 1e-12))
            return -h  # 熵越小越有把握 → 取负

    def react_batch(self, obs, masks, invisible_obs):
        all_q = []
        for eng in self.engines:
            _, q, m, _ = eng.react_batch(obs, masks, invisible_obs)
            all_q.append(np.asarray(q, dtype=np.float64))
        mask = np.asarray(m, dtype=bool)
        n = mask.shape[0]
        actions = []

        for i in range(n):
            legal = np.where(mask[i])[0]
            rows = [q[i] for q in all_q]

            # 计算各模型置信度
            confs = np.array([self._confidence(row, legal) for row in rows])
            # 归一化到权重：基准权重 × 置信度放大
            raw = self.base_w * (np.clip(confs, 0, None) ** self.power + 1e-8)
            w = raw / raw.sum()
            # 应用权重下限并重新归一化
            w = np.maximum(w, self.floor)
            w = w / w.sum()

            score = np.zeros(len(legal))
            for wi, row in zip(w, rows):
                lv = row[legal]
                sd = lv.std()
                z = (lv - lv.mean()) / sd if sd > 1e-8 else (lv - lv.mean())
                score += wi * z
            actions.append(int(legal[np.argmax(score)]))

        return actions, all_q[0].tolist(), mask.tolist(), [True] * n

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass
