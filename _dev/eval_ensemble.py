"""Q值集成评测：EnsembleEngine vs 298k champion。
用法: ENSEMBLE=298k,s42 MODE=rank AB_COUNT=... python eval_ensemble.py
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
}
ENSEMBLE = os.environ.get('ENSEMBLE', '298k,s42')
MODE = os.environ.get('MODE', 'rank')
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '1300000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '2000'))
TAG = os.environ.get('TAG', 'ens')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

names = ENSEMBLE.split(',')
t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e'+n) for n in names]
ens = EnsembleEngine(engines, mode=MODE)
champ = load_engine(PATHS['298k'], DEV, 'champ298')
print('loaded %s (%s) in %.1fs' % (names, MODE, time.time()-t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=ens, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings sample:', str(rankings)[:200], flush=True)
out = {'ensemble': names, 'mode': MODE, 'seed_start': SEED_START,
       'seed_count': SEED_COUNT, 'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt/SEED_COUNT), flush=True)
