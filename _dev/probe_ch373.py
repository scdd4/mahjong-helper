import sys, numpy as np, torch
sys.path.insert(0, '/home/sine/mortal-stage/Mortal-main/mortal')
sys.path.insert(0, '/home/sine/mortal-run')
from dataloader import FileDatasetsIter
from config import config

idx = torch.load('/home/sine/mortal-rl/file_index.pth', weights_only=True)
ds = FileDatasetsIter(version=4, file_list=idx['file_list'][:400],
                      pts=config['env']['pts'], file_batch_size=15, num_epochs=1,
                      oracle=True)
it = iter(ds)
obs_list = []; inv_list = []
for k, e in enumerate(it):
    if k >= 3000: break
    obs_list.append(e[0]); inv_list.append(e[1])
O = np.stack(obs_list); INV = np.stack(inv_list)

# channel 373: check if constant across tile axis (scalar flag) or varies
for c in [373, 421, 4, 15]:
    col = O[:, c, :]
    print(f'ch{c}: per_tile_mean range [{col.mean(0).min():.3f},{col.mean(0).max():.3f}]',
          f'row_mean std={col.mean(1).std():.3f}',
          f'unique per row sample={np.unique(col[0])[:6]}')

# riichi in invisible obs? oracle channels - check which encode opponent riichi
print('inv shape', INV.shape, 'inv max', INV.max())
