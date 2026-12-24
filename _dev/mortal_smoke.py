"""A方案冒烟测试：加载 Mortal 298k → 1v3 自对弈 2 局 → 验证 mjai 日志产出。
在服务器 /home/sine/mortal-run 下运行。
"""
import sys
import time

sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import torch
from mortal.model import Brain, DQN
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree

STATE = "/home/sine/mortal-stage/mortal_298k.pth"
LOGDIR = "/home/sine/mortal-run/logs_smoke"

t0 = time.time()
state = torch.load(STATE, weights_only=True, map_location=torch.device("cpu"))
cfg = state["config"]
version = cfg["control"].get("version", 1)
brain = Brain(version=version, conv_channels=cfg["resnet"]["conv_channels"],
              num_blocks=cfg["resnet"]["num_blocks"]).eval()
dqn = DQN(version=version).eval()
brain.load_state_dict(state["mortal"])
dqn.load_state_dict(state["current_dqn"])
print("model loaded", version, cfg["resnet"], round(time.time() - t0, 1), "s", flush=True)

dev = torch.device("cuda:1")
eng = MortalEngine(brain, dqn, is_oracle=False, version=version,
                   device=dev, enable_amp=True,
                   enable_rule_based_agari_guard=True, name="mortal")

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=eng, champion=eng, seed_start=(1, 12345), seed_count=2)
dt = time.time() - t1
print("rankings:", rankings)
print("2 sets (8 games) in %.1fs -> %.1fs/game" % (dt, dt / 8), flush=True)
