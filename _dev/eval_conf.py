"""方案C评测：ConfEngine vs 298k champion。
用法: METRIC=gap POWER=1.0 FLOOR=0.1 AB_COUNT=2000 TAG=conf_gap python eval_conf.py
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import torch
from libriichi.arena import OneVsThree
from ensemble_engine import load_engine
from conf_engine import ConfEngine

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}
METRIC = os.environ.get('METRIC', 'gap')
POWER = float(os.environ.get('POWER', '1.0'))
FLOOR = float(os.environ.get('FLOOR', '0.1'))
TEMP = float(os.environ.get('TEMP', '1.0'))
DEV = os.environ.get('AB_DEV', 'cuda:1')
SEED_START = int(os.environ.get('AB_SEED', '2900000'))
SEED_COUNT = int(os.environ.get('AB_COUNT', '2000'))
TAG = os.environ.get('TAG', 'conf')
LOGDIR = '/home/sine/mortal-run/logs_' + TAG
RESULT = '/home/sine/mortal-run/' + TAG + '_result.json'

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e' + n) for n in ('298k', 's42')]
conf = ConfEngine(engines, weights=[0.3, 0.7], metric=METRIC,
                  temperature=TEMP, power=POWER, floor=FLOOR)
champ = load_engine(PATHS['298k'], DEV, 'champ298')
print('loaded conf metric=%s power=%.2f floor=%.2f in %.1fs' %
      (METRIC, POWER, FLOOR, time.time() - t0), flush=True)

env = OneVsThree(disable_progress_bar=False, log_dir=LOGDIR)
t1 = time.time()
rankings = env.py_vs_py(challenger=conf, champion=champ,
                        seed_start=(SEED_START, 12345), seed_count=SEED_COUNT)
dt = time.time() - t1
print('rankings:', str(rankings)[:200], flush=True)
out = {'metric': METRIC, 'power': POWER, 'floor': FLOOR, 'temp': TEMP,
       'seed_start': SEED_START, 'seed_count': SEED_COUNT,
       'elapsed_sec': dt, 'rankings': rankings}
with open(RESULT, 'w') as f:
    json.dump(out, f, default=str)
print('saved %s; elapsed %.1fs (%.3fs/set)' % (RESULT, dt, dt / SEED_COUNT), flush=True)
