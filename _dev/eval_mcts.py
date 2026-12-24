"""方案A评测：MCTSEngine vs 298k champion。
用法: LOOKW=0.3 AB_COUNT=2000 TAG=mcts3 python eval_mcts.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine
from mcts_engine import MCTSEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}
LOOKW = float(os.environ.get('LOOKW', '0.3'))
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '2600000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '2000'))
TAG = os.environ.get('TAG', 'mcts')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e' + n) for n in ('298k', 's42')]
mcts = MCTSEngine(engines, weights=[0.3, 0.7], lookahead_weight=LOOKW)
champ = load_engine(PATHS['298k'], DEV, 'champ298')
print('loaded mcts lookw=%.2f in %.1fs' % (LOOKW, time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=mcts, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings:', str(rankings)[:200], flush=True)
out = {'lookahead_weight': LOOKW, 'seed_start': SEED_START,
       'seed_count': SEED_COUNT, 'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt / SEED_COUNT), flush=True)
