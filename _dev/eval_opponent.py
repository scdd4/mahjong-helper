"""Path 3 minimal viable: opponent-aware best response.

Detect opponent riichi from obs channels 373-375 (riichi_declared[1..3]).
When an opponent has declared riichi, switch to a defense-weighted strategy
(more weight on 298k, the more conservative baseline); otherwise use w37.

This is a rule-based approximation of opponent-aware best response - no
generative model needed, no training, purely inference-time.
"""
import sys, os, json, time
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
sys.path.insert(0, "/home/sine/mortal-run")

import numpy as np
from ensemble_engine import load_engine
from libriichi.arena import OneVsThree

DEF_W = os.environ.get("DEF_W", "0.6,0.4")   # defense weights when opponent riichi
NORM_W = os.environ.get("NORM_W", "0.3,0.7")  # normal weights (w37)
DEV = os.environ.get("AB_DEV", "cuda:1")
SEED = int(os.environ.get("AB_SEED", "2500000"))
COUNT = int(os.environ.get("AB_COUNT", "2000"))
TAG = os.environ.get("TAG", "opponent")

PATHS = {
    '298k': '/home/sine/mortal-stage/mortal_298k.pth',
    's42': '/home/sine/mortal-stage/s42-inference.pth',
}

class OpponentAwareEngine:
    engine_type = 'mortal'
    def __init__(self, engines, norm_w, def_w):
        self.engines = engines
        self.norm_w = norm_w
        self.def_w = def_w
        self.name = 'opponent'
        self.device = engines[0].device
        self.version = engines[0].version
        self.is_oracle = False
        self.enable_amp = True
        self.enable_quick_eval = True
        self.enable_rule_based_agari_guard = True
        self.boltzmann_epsilon = 0
        self.brain = engines[0].brain
        self.dqn = engines[0].dqn
        self.defense_count = 0

    def react_batch(self, obs, masks, invisible_obs):
        all_q = []
        for eng in self.engines:
            _, q, m, _ = eng.react_batch(obs, masks, invisible_obs)
            all_q.append(np.asarray(q, dtype=np.float64))
        mask_arr = np.asarray(m, dtype=bool)
        n = mask_arr.shape[0]
        obs_arr = np.stack(obs)  # [n, 1012, 34]
        actions = []
        for i in range(n):
            mask = mask_arr[i]
            # detect opponent riichi: channels 373-375
            opp_riichi = bool(obs_arr[i, 373:376, 0].sum() > 0)
            w = self.def_w if opp_riichi else self.norm_w
            if opp_riichi:
                self.defense_count += 1
            scores = np.zeros(all_q[0].shape[1])
            for wi, q in zip(w, all_q):
                row = q[i].copy()
                legal = row[mask]
                z = (row - legal.mean()) / legal.std() if legal.std() > 1e-8 else row - legal.mean()
                z[~mask] = -np.inf
                scores += wi * z
            scores[~mask] = -np.inf
            actions.append(int(np.argmax(scores)))
        return actions, all_q[0].tolist(), mask_arr.tolist(), [True]*n

    def start_game(self, game_idx): pass
    def end_kyoku(self, game_idx): pass
    def end_game(self, game_idx, scores): pass

t0 = time.time()
engines = [load_engine(PATHS[n], DEV, 'e'+n) for n in ['298k', 's42']]
champ = load_engine(PATHS['298k'], DEV, 'champ')
print('loaded in %.1fs' % (time.time()-t0), flush=True)
trial = OpponentAwareEngine(engines, [float(x) for x in NORM_W.split(',')],
                             [float(x) for x in DEF_W.split(',')])
env = OneVsThree(disable_progress_bar=False, log_dir='/home/sine/mortal-run/logs_'+TAG)
r = env.py_vs_py(challenger=trial, champion=champ, seed_start=(SEED,12345), seed_count=COUNT)
a = np.array(r, dtype=float); n = a.sum(); rank = (a @ np.arange(1,5))/n
p = a/n; var = sum(p[i]*(i+1-rank)**2 for i in range(4)); se = np.sqrt(var/n)
res = {'tag':TAG,'norm_w':NORM_W,'def_w':DEF_W,'n':int(n),'rankings':r,
       'rank':float(rank),'se':float(se),'ci':[float(rank-1.96*se),float(rank+1.96*se)],
       'defense_count':trial.defense_count}
json.dump(res, open('/home/sine/mortal-run/'+TAG+'_result.json','w'))
print('RESULT rank=%.5f se=%.5f CI=[%.4f,%.4f] defense=%d' % (
    rank, se, rank-1.96*se, rank+1.96*se, trial.defense_count), flush=True)
