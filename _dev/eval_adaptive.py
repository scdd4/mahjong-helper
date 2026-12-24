"""Adaptive Level-K ensemble: dynamically adjust blend weights by per-state
disagreement between teacher Q-value distributions.

Idea (test-time adaptive compute): when teachers agree, trust the proven w37
mix (0.3/0.7). When they disagree sharply, the state is ambiguous; shift toward
a more conservative blend (closer to equal) to reduce variance.

NO training, NO biased labels - purely inference-time, unsupervised.
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import numpy as np
from ensemble_engine import load_engine
from libriichi.arena import OneVsThree

WEIGHTS = os.environ.get("WEIGHTS", "0.3,0.7")
NAMES = os.environ.get("NAMES", "298k,s42")
DISCORD_T = float(os.environ.get("DISCORD_T", "0.6"))  # disagreement threshold
DEV = os.environ.get("AB_DEV", "cuda:1")
SEED = int(os.environ.get("AB_SEED", "2400000"))
COUNT = int(os.environ.get("AB_COUNT", "2000"))
TAG = os.environ.get("TAG", "adaptive")

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
    '582k': '/home/sine/mortal-stage/mortal_582500.pth',
}

class AdaptiveEngine:
    engine_type = 'mortal'
    def __init__(self, engines, base_w, discord_t):
        self.engines = engines
        self.base_w = base_w
        self.discord_t = discord_t
        self.name = 'adaptive'
        self.device = engines[0].device
        self.version = engines[0].version
        self.is_oracle = False
        self.enable_amp = True
        self.enable_quick_eval = True
        self.enable_rule_based_agari_guard = True
        self.boltzmann_epsilon = 0
        self.brain = engines[0].brain
        self.dqn = engines[0].dqn

    def _z(self, row, mask):
        legal = row[mask]
        if legal.std() > 1e-8:
            z = (row - legal.mean()) / legal.std()
        else:
            z = row - legal.mean()
        z[~mask] = -np.inf
        return z

    def react_batch(self, obs, masks, invisible_obs):
        all_q = []
        for eng in self.engines:
            _, q, m, _ = eng.react_batch(obs, masks, invisible_obs)
            all_q.append(np.asarray(q, dtype=np.float64))
        mask_arr = np.asarray(m, dtype=bool)
        n = mask_arr.shape[0]
        actions = []
        self.disagree_count = getattr(self, 'disagree_count', 0)
        for i in range(n):
            mask = mask_arr[i]
            zs = [self._z(q[i], mask) for q in all_q]
            # disagreement: top-1 action mismatch
            top1 = [int(np.argmax(z[mask])) for z in zs]
            disagree = len(set(top1)) > 1
            if disagree:
                self.disagree_count += 1
                # conservative: blend toward equal weights
                w = [0.5*(wi + 1.0/len(zs)) for wi in self.base_w]
            else:
                w = self.base_w
            scores = np.zeros(zs[0].shape)
            for wi, z in zip(w, zs):
                scores += wi * z
            scores[~mask] = -np.inf
            actions.append(int(np.argmax(scores)))
        return actions, all_q[0].tolist(), mask_arr.tolist(), [True]*n

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass

t0 = time.time()
names = NAMES.split(',')
base_w = [float(x) for x in WEIGHTS.split(',')]
engines = [load_engine(PATHS[n], DEV, 'e'+n) for n in names]
champ = load_engine(PATHS['298k'], DEV, 'champ')
print('loaded in %.1fs' % (time.time()-t0), flush=True)
trial = AdaptiveEngine(engines, base_w, DISCORD_T)
env = OneVsThree(disable_progress_bar=False, log_dir='/home/sine/mortal-run/logs_'+TAG)
r = env.py_vs_py(challenger=trial, champion=champ, seed_start=(SEED,12345), seed_count=COUNT)
a = np.array(r, dtype=float); n = a.sum(); rank = (a @ np.arange(1,5))/n
p = a/n; var = sum(p[i]*(i+1-rank)**2 for i in range(4)); se = np.sqrt(var/n)
res = {'tag':TAG,'weights':base_w,'discord_t':DISCORD_T,'n':int(n),'rankings':r,
       'rank':float(rank),'se':float(se),'ci':[float(rank-1.96*se),float(rank+1.96*se)],
       'disagree_count':getattr(trial,'disagree_count',0)}
json.dump(res, open('/home/sine/mortal-run/'+TAG+'_result.json','w'))
print('RESULT rank=%.5f se=%.5f CI=[%.4f,%.4f] disagree=%d' % (
    rank, se, rank-1.96*se, rank+1.96*se, res['disagree_count']), flush=True)
