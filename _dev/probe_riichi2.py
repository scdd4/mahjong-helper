import sys, numpy as np, torch
sys.path.insert(0, '/home/sine/mortal-stage/Mortal-main/mortal')
sys.path.insert(0, '/home/sine/mortal-run')
from dataloader import FileDatasetsIter
from config import config

idx = torch.load('/home/sine/mortal-rl/file_index.pth', weights_only=True)
ds = FileDatasetsIter(version=4, file_list=idx['file_list'][:500],
                      pts=config['env']['pts'], file_batch_size=15, num_epochs=1)
it = iter(ds)
obs_list = []
for k, e in enumerate(it):
    if k >= 4000: break
    obs_list.append(e[0])
O = np.stack(obs_list)

# print flag means for candidate channel ranges
for lo, hi in [(373, 380), (421, 428), (4, 8), (15, 23)]:
    vals = [(c, round(float(O[:, c, 0].mean()), 3)) for c in range(lo, hi)]
    print(f'ch[{lo}:{hi}]:', vals)

# check mutual exclusivity pattern of 3 consecutive channels (riichi declared per opponent)
for lo in [373, 376, 421, 424]:
    trio = O[:, lo:lo+3, 0]
    print(f'trio {lo}: any-one rate {float((trio.sum(1)>0).mean()):.3f}, '
          f'multi rate {float((trio.sum(1)>1).mean()):.3f}')
