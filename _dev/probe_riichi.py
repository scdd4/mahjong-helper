import sys, numpy as np, torch
sys.path.insert(0, '/home/sine/mortal-stage/Mortal-main/mortal')
sys.path.insert(0, '/home/sine/mortal-run')
from dataloader import FileDatasetsIter
from config import config

idx = torch.load('/home/sine/mortal-rl/file_index.pth', weights_only=True)
ds = FileDatasetsIter(version=4, file_list=idx['file_list'][:400],
                      pts=config['env']['pts'], file_batch_size=15, num_epochs=1)
it = iter(ds)
obs_list = []; acts = []
for k, e in enumerate(it):
    if k >= 3000: break
    obs_list.append(e[0]); acts.append(e[2])
O = np.stack(obs_list); A = np.array(acts)
means = A.mean(0)
rare = sorted([(int(i), float(m)) for i, m in enumerate(means)], key=lambda p: p[1])[:8]
print('action rare indices:', rare)
print('obs shape', O.shape)
# find scalar-ish binary channels (channel constant across 34 positions) that look like riichi flags
cands = []
for c in range(1, 1012):
    col = O[:, c, :]
    if col.max() <= 1 and col.min() >= 0:
        per_row = col.mean(1)
        if 0.02 < per_row.mean() < 0.4 and np.allclose(per_row, np.round(per_row)):
            cands.append((c, round(float(per_row.mean()), 3)))
print('binary scalar channel candidates:', cands[:30])
