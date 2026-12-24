"""严格镜像 A/B：582.5k (challenger) vs 298k (champion)。
输出逐组排名到 JSON，供配对统计。在服务器 /home/sine/mortal-run 下运行。
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

import torch
from mortal.model import Brain, DQN
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree

CHAL = "/home/sine/mortal-stage/mortal_582500.pth"
CHAMP = "/home/sine/mortal-stage/mortal_298k.pth"
LOGDIR = "/home/sine/mortal-run/logs_ab582"
SEED_START = int(os.environ.get("AB_SEED", "700000"))
SEED_COUNT = int(os.environ.get("AB_COUNT", "2000"))
DEV = os.environ.get("AB_DEV", "cuda:1")


def load_engine(path, name, dev):
    state = torch.load(path, weights_only=True, map_location=torch.device("cpu"))
    cfg = state["config"]
    version = cfg["control"].get("version", 1)
    brain = Brain(version=version, conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).eval()
    dqn = DQN(version=version).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    eng = MortalEngine(brain, dqn, is_oracle=False, version=version,
                       device=torch.device(dev), enable_amp=True,
                       enable_rule_based_agari_guard=True, name=name)
    return eng, state.get("steps")


t0 = time.time()
chal, chal_steps = load_engine(CHAL, "chal582", DEV)
champ, champ_steps = load_engine(CHAMP, "champ298", DEV)
print("loaded chal=%s champ=%s in %.1fs" % (chal_steps, champ_steps, time.time()-t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=chal, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print("rankings type:", type(rankings), flush=True)
print("rankings sample:", str(rankings)[:500], flush=True)

# rankings 形如 [(chal_rank, [r0,r1,r2,r3]), ...] 或类似；原样落盘
out = {
    "challenger": CHAL, "champion": CHAMP,
    "chal_steps": chal_steps, "champ_steps": champ_steps,
    "seed_start": SEED_START, "seed_count": SEED_COUNT,
    "elapsed_sec": dt, "rankings": rankings,
}
with open("/home/sine/mortal-run/ab582_result.json", "w") as f:
    json.dump(out, f, default=str)
print("saved ab582_result.json; elapsed %.1fs (%.3fs/set)" % (dt, dt/SEED_COUNT), flush=True)
