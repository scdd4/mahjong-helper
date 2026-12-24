"""增强版编码器训练 v3：CNN + 候选间 Self-Attention（论文 Transformer 范式）。

依据 Text-is-Bottleneck (arXiv 2610.34791)：
- 2.6M CNN 达 80.6% 一致率，Transformer encoder 达 94.7%
- 当前生产 CNN 仅 ~30 万参数、一致率 ~73%，存在显著欠拟合

本脚本用 687 万 Mortal 标签样本（论文仅 100k），训练 200 万参数增强编码器。
目标：一致率 73% -> 90%+，验证"表征升级"假设。

用法（服务器 GPU1）：
  cd /home/sine/mortal-run && CUDA_VISIBLE_DEVICES=1 /home/sine/anaconda3/bin/python \
      train_encoder_v3.py --data /home/sine/mjtrain/encoder/data_x64k.npz \
      --out /home/sine/mjtrain/encoder/model_v3.pt --max-samples 2000000 --epochs 12
"""
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderV3(nn.Module):
    """增强编码器：深 CNN + 候选间 self-attention + 全局特征融合。"""

    def __init__(self, cnn_ch=256, n_blocks=4, heads=8):
        super().__init__()
        # 候选表征：每个候选 = [手牌34, 候选牌34, 元数据4] = 72 维
        layers = [nn.Conv1d(72, cnn_ch, 3, padding=1), nn.Mish(inplace=True)]
        for _ in range(n_blocks - 1):
            layers += [nn.Conv1d(cnn_ch, cnn_ch, 3, padding=1), nn.Mish(inplace=True)]
        self.conv = nn.Sequential(*layers)

        # 候选间 self-attention（14 个候选）
        self.attn = nn.MultiheadAttention(cnn_ch, num_heads=heads, batch_first=True)
        self.norm1 = nn.LayerNorm(cnn_ch)
        self.ff = nn.Sequential(
            nn.Linear(cnn_ch, cnn_ch * 2), nn.Mish(inplace=True),
            nn.Linear(cnn_ch * 2, cnn_ch))
        self.norm2 = nn.LayerNorm(cnn_ch)

        # 全局特征：手牌34 + 标量24 = 58
        self.global_mlp = nn.Sequential(
            nn.Linear(58, cnn_ch), nn.Mish(inplace=True),
            nn.Linear(cnn_ch, cnn_ch), nn.Mish(inplace=True))

        # 打分头：候选表征 + 全局 = 2*cnn_ch
        self.head = nn.Sequential(
            nn.Linear(cnn_ch * 2, cnn_ch), nn.Mish(inplace=True),
            nn.Linear(cnn_ch, 1))

    def forward(self, tiles, scalar, cand, candmeta):
        B = tiles.shape[0]
        hand_rep = tiles.unsqueeze(1).expand(-1, 14, -1)          # (B,14,34)
        cand_input = torch.cat([hand_rep, cand, candmeta], dim=2)  # (B,14,72)
        h = self.conv(cand_input.transpose(1, 2)).transpose(1, 2)  # (B,14,C)

        # self-attention + 残差
        a, _ = self.attn(h, h, h)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ff(h))

        g = self.global_mlp(torch.cat([tiles, scalar], dim=1))     # (B,C)
        g = g.unsqueeze(1).expand(-1, 14, -1)
        scores = self.head(torch.cat([h, g], dim=2)).squeeze(-1)   # (B,14)

        mask = cand.sum(dim=2) > 0
        scores = scores.masked_fill(~mask, -1e9)
        return scores, mask


def load_data(path, max_samples, device, seed=42):
    d = np.load(path)
    N = len(d["y"])
    rng = np.random.RandomState(seed)
    idx = np.arange(N)
    rng.shuffle(idx)
    if max_samples and max_samples < N:
        idx = idx[:max_samples]
    idx = torch.tensor(idx, dtype=torch.long)
    X = (
        torch.tensor(d["X_tiles"][idx.numpy()], dtype=torch.float32),
        torch.tensor(d["X_scalar"][idx.numpy()], dtype=torch.float32),
        torch.tensor(d["X_cand"][idx.numpy()], dtype=torch.float32),
        torch.tensor(d["X_candmeta"][idx.numpy()], dtype=torch.float32),
    )
    y = torch.tensor(d["y"][idx.numpy()], dtype=torch.long)
    X = tuple(t.to(device) for t in X)
    y = y.to(device)
    return X, y


def evaluate(model, X, y, idx, batch=4096):
    model.eval()
    c, n = 0, 0
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            scores, _ = model(X[0][b], X[1][b], X[2][b], X[3][b])
            c += (scores.argmax(1) == y[b]).sum().item()
            n += len(b)
    return c / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/sine/mjtrain/encoder/data_x64k.npz")
    ap.add_argument("--out", default="/home/sine/mjtrain/encoder/model_v3.pt")
    ap.add_argument("--max-samples", type=int, default=2000000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device(args.device)
    print("loading data...", flush=True)
    X, y = load_data(args.data, args.max_samples, dev)
    N = len(y)
    print("samples", N, "mem GB", sum(t.numel() * 4 for t in X) / 1e9, flush=True)

    n_va = int(N * 0.05)
    perm = torch.randperm(N, device=dev)
    va, tr = perm[:n_va], perm[n_va:]

    model = EncoderV3().to(dev)
    params = sum(p.numel() for p in model.parameters())
    print("params", params, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = 0.0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        p = tr[torch.randperm(len(tr), device=dev)]
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for i in range(0, len(p), args.batch):
            b = p[i:i + args.batch]
            scores, _ = model(X[0][b], X[1][b], X[2][b], X[3][b])
            loss = F.cross_entropy(scores, y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * len(b)
            tot_correct += (scores.argmax(1) == y[b]).sum().item()
            tot_n += len(b)
        sched.step()
        acc = evaluate(model, X, y, va)
        print("ep%02d loss %.4f train %.4f val %.4f lr %.2e elapsed %.0fs"
              % (ep, tot_loss / tot_n, tot_correct / tot_n, acc,
                 sched.get_last_lr()[0], time.time() - t0), flush=True)
        if acc > best:
            best = acc
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "acc": acc, "epoch": ep, "params": params}, args.out)
    print("BEST val acc %.4f saved to %s" % (best, args.out), flush=True)


if __name__ == "__main__":
    main()
