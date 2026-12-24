"""Q值集成引擎：融合多个 Mortal 模型的决策，不修改任何权重。
支持两种融合模式：
- 'mean': Q值标准化后平均（需尺度一致）
- 'rank': Borda排名融合（对尺度不敏感，更稳健）
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import torch
import numpy as np
from mortal.model import Brain, DQN
from mortal.engine import MortalEngine


def load_engine(path, dev, name):
    state = torch.load(path, weights_only=True, map_location=torch.device("cpu"))
    cfg = state.get("config")
    v = cfg["control"].get("version", 1) if cfg else 4
    c = cfg["resnet"]["conv_channels"] if cfg else 192
    b = cfg["resnet"]["num_blocks"] if cfg else 40
    brain = Brain(version=v, conv_channels=c, num_blocks=b).eval()
    dqn = DQN(version=v).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    return MortalEngine(brain, dqn, is_oracle=False, version=v,
                        device=torch.device(dev), enable_amp=True,
                        enable_rule_based_agari_guard=True, name=name)


class EnsembleEngine:
    """包装多个 MortalEngine，融合其 Q 值输出。"""
    engine_type = 'mortal'

    def __init__(self, engines, mode='rank', weights=None):
        self.engines = engines
        self.mode = mode
        self.weights = weights or [1.0/len(engines)]*len(engines)
        self.name = 'ensemble'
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

    def react_batch(self, obs, masks, invisible_obs):
        all_q = []
        for eng in self.engines:
            _, q, m, _ = eng.react_batch(obs, masks, invisible_obs)
            all_q.append(np.asarray(q, dtype=np.float64))
        masks_arr = np.asarray(m, dtype=bool)
        n = masks_arr.shape[0]
        actions = []
        for i in range(n):
            mask = masks_arr[i]
            if self.mode == 'rank':
                # Borda: 每个模型对合法动作排名，取加权排名和最小
                scores = np.zeros(all_q[0].shape[1])
                for w, q in zip(self.weights, all_q):
                    row = q[i].copy()
                    row[~mask] = -np.inf
                    # 合法动作按Q降序排名
                    legal_idx = np.where(mask)[0]
                    order = legal_idx[np.argsort(-row[legal_idx])]
                    for r, idx in enumerate(order):
                        scores[idx] += w * r
                scores[~mask] = np.inf
                actions.append(int(np.argmin(scores)))
            else:  # mean of z-scored Q
                scores = np.zeros(all_q[0].shape[1])
                for w, q in zip(self.weights, all_q):
                    row = q[i].copy()
                    legal = row[mask]
                    if legal.std() > 1e-8:
                        z = (row - legal.mean()) / legal.std()
                    else:
                        z = row - legal.mean()
                    z[~mask] = -np.inf
                    scores += w * z
                actions.append(int(np.argmax(scores)))
        return actions, all_q[0].tolist(), masks_arr.tolist(), [True]*n

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass
