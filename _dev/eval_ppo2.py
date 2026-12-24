"""严格镜像 A/B：PPO2 best checkpoint (challenger) vs w37 集成 (champion)。
判定口径：配对 rank，95%CI 排除 2.5 且严格优于 w37(2.4722) 才接入生产。
用法: AB_COUNT=4000 python eval_ppo2.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine, EnsembleEngine

CHAL = os.environ.get("CHAL", "/home/sine/mortal-ppo2/best.pth")
DEV = os.environ.get("AB_DEV", "cuda:1")
SEED_START = int(os.environ.get("AB_SEED", "2400000"))
SEED_COUNT = int(os.environ.get("AB_COUNT", "4000"))
TAG = os.environ.get("TAG", "ppo2ab")
LOGDIR = "/home/sine/mortal-run/logs_" + TAG
RESULT = "/home/sine/mortal-run/" + TAG + "_result.json"

t0 = time.time()
# challenger: PPO2 best
chal = load_engine(CHAL, DEV, "chal_ppo2")
# champion: w37 ensemble = 0.3*298k + 0.7*s42
e298 = load_engine("/home/sine/mortal-stage/mortal_298k.pth", DEV, "e298")
es42 = load_engine("/home/sine/mortal-stage/s42-inference.pth", DEV, "es42")
champ = EnsembleEngine([e298, es42], mode="mean", weights=[0.3, 0.7])
print("loaded in %.1fs" % (time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=chal, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print("rankings sample:", str(rankings)[:300], flush=True)
out = {"challenger": CHAL, "champion": "w37(0.3*298k+0.7*s42)",
       "seed_start": SEED_START, "seed_count": SEED_COUNT,
       "elapsed_sec": dt, "rankings": rankings}
with open(RESULT, "w") as f:
    json.dump(out, f, default=str)
print("saved %s; elapsed %.1fs (%.3fs/set)" % (RESULT, dt, dt/SEED_COUNT), flush=True)
