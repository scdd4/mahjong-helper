"""三成员Q值集成评测：challenger=三成员集成 vs champion=w37(0.3*298k+0.7*s42)。
用法: ENSEMBLE=298k,s42,582k WEIGHTS=0.25,0.6,0.15 AB_COUNT=500 TAG=3way_a python eval_3way.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine, EnsembleEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    '582k': '/home/sine/mortal-stage/mortal_582500.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}
ENSEMBLE = os.environ.get('ENSEMBLE', '298k,s42,582k')
WEIGHTS = os.environ.get('WEIGHTS', '0.25,0.6,0.15')
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '5000000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '500'))
TAG = os.environ.get('TAG', '3way')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

names = ENSEMBLE.split(',')
w = [float(x) for x in WEIGHTS.split(',')]
assert len(w) == len(names), 'weights length mismatch'
assert abs(sum(w) - 1.0) < 1e-6, 'weights must sum to 1'

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e' + n) for n in names]
chal = EnsembleEngine(engines, mode='mean', weights=w)
# champion = w37 集成
champ_engines = [load_engine(PATHS['298k'], DEV, 'c298'), load_engine(PATHS['s42'], DEV, 'cs42')]
champ = EnsembleEngine(champ_engines, mode='mean', weights=[0.3, 0.7])
print('loaded challenger=%s w=%s vs champion=w37 in %.1fs' % (names, w, time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=chal, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings:', str(rankings)[:200], flush=True)
out = {'ensemble': names, 'weights': w, 'seed_start': SEED_START, 'seed_count': SEED_COUNT,
       'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt / SEED_COUNT), flush=True)
