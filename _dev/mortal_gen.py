"""A方案数据生成：Mortal 298k 1v3 自对弈，产出 mjai 日志（全部决策=强教师标签）。

700 sets × 4 hanchan = 2800 hanchan ≈ 180 万决策。
日志: /home/sine/mortal-run/logs_full/{seed}_{key}_{split}.json.gz
"""
import sys
import time

sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import torch
from mortal.model import Brain, DQN
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree

STATE = "/home/sine/mortal-stage/mortal_298k.pth"
LOGDIR = "/home/sine/mortal-run/logs_full"
SEED_START = 100000
SEED_COUNT = 700
KEY = 987654321

state = torch.load(STATE, weights_only=True, map_location=torch.device("cpu"))
cfg = state["config"]
version = cfg["control"].get("version", 1)
brain = Brain(version=version, conv_channels=cfg["resnet"]["conv_channels"],
              num_blocks=cfg["resnet"]["num_blocks"]).eval()
dqn = DQN(version=version).eval()
brain.load_state_dict(state["mortal"])
dqn.load_state_dict(state["current_dqn"])
print("model loaded", flush=True)

dev = torch.device("cuda:1")
eng = MortalEngine(brain, dqn, is_oracle=False, version=version,
                   device=dev, enable_amp=True,
                   enable_rule_based_agari_guard=True, name="mortal")

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t0 = time.time()
# 分批跑，每批 50 sets，方便断点续跑与进度观察
BATCH = 50
done = 0
for b in range(SEED_COUNT // BATCH):
    s0 = SEED_START + b * BATCH
    rankings = env.py_vs_py(challenger=eng, champion=eng,
                            seed_start=(s0, KEY), seed_count=BATCH)
    done += BATCH
    dt = time.time() - t0
    print("batch %d done, sets=%d, elapsed=%.0fs, eta=%.0fs, rankings=%s"
          % (b, done, dt, dt / done * (SEED_COUNT - done), rankings), flush=True)
print("GEN_DONE", flush=True)
