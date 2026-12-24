"""通用去重重训：任意 mortal npz → 去重 → 唯一状态切分 → 训练 → 保存最优。

用法: python dedup_train2.py <npz路径> <输出pt路径>
"""
import sys
import time
from collections import Counter, defaultdict
import hashlib

import numpy as np
import torch
import torch.nn as nn

from train_encoder import Encoder

npz_path = sys.argv[1] if len(sys.argv) > 1 else "/home/sine/mjtrain/encoder/data_mortal_aligned.npz"
out_path = sys.argv[2] if len(sys.argv) > 2 else "/home/sine/mjtrain/encoder/model_mortal_aligned.pt"

d = np.load(npz_path)
arr = np.ascontiguousarray(d["X_tiles"])
arr2 = np.ascontiguousarray(d["X_scalar"])
arr3 = np.ascontiguousarray(d["X_cand"])
arr4 = np.ascontiguousarray(d["X_candmeta"])
y = np.asarray(d["y"])
keys = [hashlib.blake2b(arr[i].tobytes() + arr2[i].tobytes() + arr3[i].tobytes() +
                        arr4[i].tobytes(), digest_size=16).digest() for i in range(len(y))]
groups = defaultdict(list)
for i, k in enumerate(keys):
    groups[k].append(i)
reps = []
for k, idx in groups.items():
    labs = [int(y[i]) for i in idx]
    maj = Counter(labs).most_common(1)[0][0]
    reps.append(next(i for i in idx if int(y[i]) == maj))
reps = np.array(reps)
print("samples", len(y), "unique states:", len(reps), flush=True)

dev = torch.device("cuda:1")
rng = np.random.RandomState(42)
perm = rng.permutation(len(reps))
n_va = len(reps) // 10
va_idx = torch.tensor(reps[perm[:n_va]], dtype=torch.long).to(dev)
tr_idx = torch.tensor(reps[perm[n_va:]], dtype=torch.long).to(dev)

X = [torch.tensor(d["X_tiles"], dtype=torch.float32).to(dev),
     torch.tensor(d["X_scalar"], dtype=torch.float32).to(dev),
     torch.tensor(d["X_cand"], dtype=torch.float32).to(dev),
     torch.tensor(d["X_candmeta"], dtype=torch.float32).to(dev)]
Y = torch.tensor(y, dtype=torch.long).to(dev)

model = Encoder().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
EPOCHS = 20
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
crit = nn.CrossEntropyLoss()


def evaluate(idx):
    model.eval()
    c = 0
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            b = idx[i:i + 2048]
            s, _ = model(X[0][b], X[1][b], X[2][b], X[3][b])
            c += (s.argmax(1) == Y[b]).sum().item()
    return c / len(idx)


t0 = time.time()
best = 0
for ep in range(EPOCHS):
    model.train()
    p = tr_idx[torch.randperm(len(tr_idx), device=dev)]
    for i in range(0, len(p), 512):
        b = p[i:i + 512]
        s, _ = model(X[0][b], X[1][b], X[2][b], X[3][b])
        loss = crit(s, Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    sched.step()
    v = evaluate(va_idx)
    if v > best:
        best = v
        torch.save({"model": model.state_dict(), "acc": v, "dedup": True,
                    "unique_states": int(len(reps))}, out_path)
    print("ep%02d train_acc %.4f val_unseen %.4f" % (ep, evaluate(tr_idx[:20000]), v), flush=True)
print("BEST unseen-state agreement %.4f -> %s" % (best, out_path))
print("done in %.0fs" % (time.time() - t0))
