"""通用镜像 A/B：任意 challenger 权重 vs 298k champion。
用法: CHAL_PATH=... CHAL_NAME=... AB_SEED=... AB_COUNT=... AB_DEV=... python eval_soup.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import torch
from mortal.model import Brain, DQN
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree

CHAL = os.environ["CHAL_PATH"]
CHAL_NAME = os.environ.get("CHAL_NAME", "chal")
CHAMP = "/home/sine/mortal-stage/mortal_298k.pth"
LOGDIR = os.environ.get("LOGDIR", "/home/sine/mortal-run/logs_soup")
SEED_START = int(os.environ.get("AB_SEED", "900000"))
SEED_COUNT = int(os.environ.get("AB_COUNT", "2000"))
DEV = os.environ.get("AB_DEV", "cuda:0")
RESULT = os.environ.get("RESULT", "/home/sine/mortal-run/soup_result.json")


def load_engine(path, name, dev, version=None, cc=None, nb=None):
    state = torch.load(path, weights_only=True, map_location=torch.device("cpu"))
    cfg = state.get("config")
    v = version or (cfg["control"].get("version", 1) if cfg else 4)
    c = cc or (cfg["resnet"]["conv_channels"] if cfg else 192)
    b = nb or (cfg["resnet"]["num_blocks"] if cfg else 40)
    brain = Brain(version=v, conv_channels=c, num_blocks=b).eval()
    dqn = DQN(version=v).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    return MortalEngine(brain, dqn, is_oracle=False, version=v,
                        device=torch.device(dev), enable_amp=True,
                        enable_rule_based_agari_guard=True, name=name)


t0 = time.time()
chal = load_engine(CHAL, CHAL_NAME, DEV)
champ = load_engine(CHAMP, "champ298", DEV)
print("loaded in %.1fs" % (time.time()-t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=chal, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print("rankings sample:", str(rankings)[:200], flush=True)
out = {"challenger": CHAL, "champion": CHAMP, "seed_start": SEED_START,
       "seed_count": SEED_COUNT, "elapsed_sec": dt, "rankings": rankings}
with open(RESULT, "w") as f:
    json.dump(out, f, default=str)
print("saved %s; elapsed %.1fs (%.3fs/set)" % (RESULT, dt, dt/SEED_COUNT), flush=True)
