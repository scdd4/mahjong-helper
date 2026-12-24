"""Q值集成权重配比评测：EnsembleEngine(带weights) vs 298k champion。
用法: ENSEMBLE=298k,s42 WEIGHTS=0.7,0.3 MODE=mean AB_COUNT=2000 TAG=w73 python eval_weight.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from mortal.engine import MortalEngine
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine, EnsembleEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    '582k': '/home/sine/mortal-stage/mortal_582500.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
    'rl': '/home/sine/mortal-rl/best.pth',
    'rl2': '/home/sine/mortal-rl2/best.pth',
}
ENSEMBLE = os.environ.get('ENSEMBLE', '298k,s42')
WEIGHTS = os.environ.get('WEIGHTS', '')
MODE = os.environ.get('MODE', 'mean')
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '1800000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '2000'))
TAG = os.environ.get('TAG', 'wtest')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

names = ENSEMBLE.split(',')
w = [float(x) for x in WEIGHTS.split(',')] if WEIGHTS else None
if w and len(w) != len(names):
    raise ValueError('weights length mismatch: %s vs %s' % (w, names))
t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e'+n) for n in names]
ens = EnsembleEngine(engines, mode=MODE, weights=w)
champ = load_engine(PATHS['298k'], DEV, 'champ298')
print('loaded %s (%s) weights=%s in %.1fs' % (names, MODE, w, time.time()-t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=ens, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings sample:', str(rankings)[:200], flush=True)
out = {'ensemble': names, 'mode': MODE, 'weights': w, 'seed_start': SEED_START,
       'seed_count': SEED_COUNT, 'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt/SEED_COUNT), flush=True)
