"""训练结果监督价值网络：V(obs) → 预测最终顺位（1-4）。

新范式：现有 Mortal DQN 用时序差分（单步奖励），本网络用对局最终结果作监督，
学习"这个局面最终会拿第几名"，作为学习式前瞻的评估信号。

架构：复用 Mortal Brain 的 ResNet 编码器（1012×34 → 192ch×40blocks），
接一个价值头输出标量顺位预测。用 MSE 损失回归到 (rank-2.5)/1.5 ∈ [-1,1]。

用法: python train_value.py <data.npz> <out.pth> [epochs]
"""
import sys, os, time, numpy as np, torch
import torch.nn as nn
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
from mortal.model import Brain

DATA = sys.argv[1]
OUT = sys.argv[2]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
DEV = 'cuda:1'

d = np.load(DATA)
X = torch.from_numpy(d['X']).float()      # (N, 1012, 34)
y = torch.from_numpy(d['y']).float()      # (N,) rank 1-4
y = (y - 2.5) / 1.5                        # 归一化到 [-1, 1]
N = len(X)
print('data N=%d X=%s y=[%.3f,%.3f]' % (N, str(X.shape), y.min().item(), y.max().item()), flush=True)

class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.brain = Brain(version=4, conv_channels=192, num_blocks=40)
        self.head = nn.Sequential(
            nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        # Brain 输出 (B, C, H, W) 特征图，全局平均池化
        h = self.brain(x)
        if h.dim() == 4:
            h = h.mean(dim=(2, 3))
        return self.head(h).squeeze(-1)

model = ValueNet().to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
lossf = nn.MSELoss()

bs = 256
for ep in range(EPOCHS):
    perm = torch.randperm(N)
    tot = 0.0
    t0 = time.time()
    for i in range(0, N, bs):
        idx = perm[i:i+bs]
        xb = X[idx].to(DEV)
        yb = y[idx].to(DEV)
        pred = model(xb)
        loss = lossf(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(idx)
    mse = tot / N
    print('epoch %d/%d mse=%.5f rmse=%.4f (%.1fs)' % (
        ep+1, EPOCHS, mse, mse**0.5, time.time()-t0), flush=True)

torch.save({'model': model.state_dict(), 'mse': mse}, OUT)
print('SAVED %s' % OUT, flush=True)
