"""一步前瞻覆盖层：Mortal 结构上缺失的搜索能力。
思路：对每个候选弃牌，克隆状态→应用弃牌→（简化）重新编码→评估下一巡最优Q。
由于完整一圈模拟复杂，先用"弃牌后自家状态"的向听/进张作为前瞻信号，
与 Mortal Q 值融合。这是可离线验证的最小可行版本。
"""
import sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import numpy as np
from mortal.engine import MortalEngine


class LookaheadEngine:
    """包装 MortalEngine，用精确向听/进张信号修正 Q 值排序。"""
    engine_type = 'mortal'

    def __init__(self, base_engine, shanten_weight=0.0, ukeire_weight=0.0):
        self.base = base_engine
        self.shanten_weight = shanten_weight
        self.ukeire_weight = ukeire_weight
        self.name = 'lookahead'
        self.device = base_engine.device
        self.version = base_engine.version
        self.is_oracle = False
        self.enable_amp = base_engine.enable_amp
        self.enable_quick_eval = base_engine.enable_quick_eval
        self.enable_rule_based_agari_guard = base_engine.enable_rule_based_agari_guard
        self.boltzmann_epsilon = 0
        self.boltzmann_temp = 1
        self.top_p = 1
        self.stochastic_latent = False
        self.brain = base_engine.brain
        self.dqn = base_engine.dqn

    def react_batch(self, obs, masks, invisible_obs):
        actions, q_out, m, is_greedy = self.base.react_batch(obs, masks, invisible_obs)
        # 前瞻信号需要从 game_state 获取，但 react_batch 只收到 obs/masks
        # 这里保持与 base 一致（占位），真正的信号注入需在 arena 层用 game_state
        return actions, q_out, m, is_greedy

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass
