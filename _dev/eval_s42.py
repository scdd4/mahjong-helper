"""严格镜像 A/B：S42 (challenger) vs 298k (champion)。
S42 是纯推理权重（无 config），硬编码 v4 架构 192ch×40blocks。
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import torch
from mortal.model import Brain, DQN
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree

CHAL = "/home/sine/mortal-stage/s42-inference.pth"
CHAMP = "/home/sine/mortal-stage/mortal_298k.pth"
LOGDIR = "/home/sine/mortal-run/logs_abs42"
SEED_START = int(os.environ.get("AB_SEED", "800000"))
SEED_COUNT = int(os.environ.get("AB_COUNT", "2000"))
DEV = os.environ.get("AB_DEV", "cuda:0")


def load_chal(path, dev):
    state = torch.load(path, weights_only=True, map_location=torch.device("cpu"))
    brain = Brain(version=4, conv_channels=192, num_blocks=40).eval()
    dqn = DQN(version=4).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    return MortalEngine(brain, dqn, is_oracle=False, version=4,
                        device=torch.device(dev), enable_amp=True,
                        enable_rule_based_agari_guard=True, name="chalS42")


def load_champ(path, dev):
    state = torch.load(path, weights_only=True, map_location=torch.device("cpu"))
    cfg = state["config"]
    version = cfg["control"].get("version", 1)
    brain = Brain(version=version, conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).eval()
    dqn = DQN(version=version).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    return MortalEngine(brain, dqn, is_oracle=False, version=version,
                        device=torch.device(dev), enable_amp=True,
                        enable_rule_based_agari_guard=True, name="champ298")


t0 = time.time()
chal = load_chal(CHAL, DEV)
champ = load_champ(CHAMP, DEV)
print("loaded in %.1fs" % (time.time()-t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=chal, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print("rankings sample:", str(rankings)[:300], flush=True)
out = {"challenger": CHAL, "champion": CHAMP, "seed_start": SEED_START,
       "seed_count": SEED_COUNT, "elapsed_sec": dt, "rankings": rankings}
with open("/home/sine/mortal-run/abs42_result.json", "w") as f:
    json.dump(out, f, default=str)
print("saved abs42_result.json; elapsed %.1fs (%.3fs/set)" % (dt, dt/SEED_COUNT), flush=True)
