"""范式级评测：SearchEngine（完整对局多步前瞻）vs 298k champion。
用法: AB_DEV=cuda:1 AB_COUNT=2000 AB_SEED=3900000 TAG=search_v3 SEARCHW=0.3 DEPTH=2 python eval_search.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine
from search_engine import SearchEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}
SEARCHW = float(os.environ.get('SEARCHW', '0.3'))
DEPTH = int(os.environ.get('DEPTH', '2'))
TOPK = int(os.environ.get('TOPK', '5'))
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '3900000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '2000'))
TAG = os.environ.get('TAG', 'search')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e' + n) for n in ('298k', 's42')]
search = SearchEngine(engines, weights=[0.3, 0.7], search_weight=SEARCHW, depth=DEPTH, top_k=TOPK)
champ = load_engine(PATHS['298k'], DEV, 'champ298')
print('loaded search_weight=%.2f depth=%d topk=%d in %.1fs' % (SEARCHW, DEPTH, TOPK, time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=search, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings:', str(rankings)[:200], flush=True)
out = {'search_weight': SEARCHW, 'depth': DEPTH, 'top_k': TOPK, 'seed_start': SEED_START, 'seed_count': SEED_COUNT,
       'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt / SEED_COUNT), flush=True)
