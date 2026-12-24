"""诊断编码器低一致率根因：分数据源一致率 + 标签冲突率 + 特征重要性。"""
import numpy as np
import torch
import sys
sys.path.insert(0, "/home/sine/mjtrain")
from train_encoder import Encoder

d = np.load("/home/sine/mjtrain/encoder/data.npz")
ck = torch.load("/home/sine/mjtrain/encoder/model.pt", weights_only=False)
model = Encoder()
model.load_state_dict(ck["model"])
model.eval()

Xt = torch.tensor(d["X_tiles"], dtype=torch.float32)
Xs = torch.tensor(d["X_scalar"], dtype=torch.float32)
Xc = torch.tensor(d["X_cand"], dtype=torch.float32)
Xm = torch.tensor(d["X_candmeta"], dtype=torch.float32)
y = d["y"]
kinds = d["kinds"]
profiles = d.get("kinds")

# 全量推理
preds = []
with torch.no_grad():
    for i in range(0, len(y), 2048):
        s, mask = model(Xt[i:i+2048], Xs[i:i+2048], Xc[i:i+2048], Xm[i:i+2048])
        preds.extend(s.argmax(1).numpy())
preds = np.array(preds)

for k in ("human", "selfplay"):
    idx = kinds == k
    print(k, "n", idx.sum(), "acc", round((preds[idx] == y[idx]).mean(), 4))

# 标签分布 vs 预测分布
from collections import Counter
print("label dist", sorted(Counter(y).items())[:15])
print("pred dist", sorted(Counter(preds).items())[:15])

# 检查候选槽位：标签对应的候选是否总是有效
cand = d["X_cand"]
yvalid = np.array([cand[i, y[i]].sum() > 0 for i in range(len(y))])
print("label valid", yvalid.mean(), "invalid", (~yvalid).sum())

# 同一手牌+相同候选，标签是否冲突（人类数据内在噪声）
keys = {}
conflict = 0
conflict_n = 0
for i in range(len(y)):
    if kinds[i] != "human":
        continue
    key = (d["X_tiles"][i].tobytes(), d["X_cand"][i].tobytes())
    if key in keys and keys[key] != y[i]:
        conflict_n += 1
    keys[key] = y[i]
print("human duplicate-conflict", conflict_n, "/", len(keys))
