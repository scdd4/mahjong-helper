"""方案B评测：VoteEngine vs 298k champion。
用法: MODE=weight SIGMA=0.15 NVOTES=16 AB_COUNT=2000 TAG=vote_w15 python eval_vote.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine
from vote_engine import VoteEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    '582k': '/home/sine/mortal-stage/mortal_582500.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}
MODE = os.environ.get('MODE', 'weight')
SIGMA = float(os.environ.get('SIGMA', '0.15'))
NVOTES = int(os.environ.get('NVOTES', '16'))
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '2500000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '2000'))
TAG = os.environ.get('TAG', 'vote')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e' + n) for n in ('298k', 's42')]
vote = VoteEngine(engines, weights=[0.3, 0.7], sigma=SIGMA, n_votes=NVOTES, mode=MODE)
champ = load_engine(PATHS['298k'], DEV, 'champ298')
print('loaded vote mode=%s sigma=%.3f n=%d in %.1fs' % (MODE, SIGMA, NVOTES, time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=vote, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings:', str(rankings)[:200], flush=True)
out = {'mode': MODE, 'sigma': SIGMA, 'n_votes': NVOTES, 'seed_start': SEED_START,
       'seed_count': SEED_COUNT, 'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt / SEED_COUNT), flush=True)
