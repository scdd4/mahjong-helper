"""范式级评测：RolloutEngine（完整对局因果效应）vs w37。
用法: RW=0.3 TOPK=3 AB_COUNT=300 TAG=roll_a python eval_rollout.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine, EnsembleEngine
from rollout_engine import RolloutEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}
RW = float(os.environ.get('RW', '0.3'))
TOPK = int(os.environ.get('TOPK', '3'))
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '6000000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '300'))
TAG = os.environ.get('TAG', 'roll')

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e' + n) for n in ('298k', 's42')]
chal = RolloutEngine(engines, weights=[0.3, 0.7], rollout_weight=RW, top_k=TOPK)
champ_engines = [load_engine(PATHS['298k'], DEV, 'c298'), load_engine(PATHS['s42'], DEV, 'cs42')]
champ = EnsembleEngine(champ_engines, mode='mean', weights=[0.3, 0.7])
print('loaded rollout_weight=%.2f topk=%d in %.1fs' % (RW, TOPK, time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir='/home/sine/mortal-run/logs_' + TAG)
t1 = time.time()
rankings = env.py_vs_py(challenger=chal, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings:', str(rankings)[:200], flush=True)
out = {'rollout_weight': RW, 'top_k': TOPK, 'seed_start': SEED_START, 'seed_count': SEED_COUNT,
       'elapsed_sec': dt, 'rankings': rankings}
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt / SEED_COUNT), flush=True)
