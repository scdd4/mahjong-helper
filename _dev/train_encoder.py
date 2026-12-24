"""结构化编码器训练：prompt → 候选动作分类（带候选掩码）。

架构（参考 Text Is the Bottleneck 的 CNN 编码器）：
  手牌(34) + 候选牌(14×34) → 1D CNN 提取候选表征
  标量(24) + 候选元数据(14×4) → 拼接
  → 每候选打分 → masked softmax 分类

目标：一致率 ≥ 77%（文本 LLM 水平），推理 <5ms。
"""
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 候选表征：每个候选 = 手牌34 + 候选牌34 + 元数据4 = 72 维
        self.conv = nn.Sequential(
            nn.Conv1d(72, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(34 + 24, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 128, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, tiles, scalar, cand, candmeta):
        B = tiles.shape[0]
        # 每个候选的输入: [手牌34, 候选牌34, 元数据4]
        hand_rep = tiles.unsqueeze(1).expand(-1, 14, -1)         # (B,14,34)
        cand_input = torch.cat([hand_rep, cand, candmeta], dim=2)  # (B,14,72)
        h = self.conv(cand_input.transpose(1, 2)).transpose(1, 2)  # (B,14,128)
        g = self.global_mlp(torch.cat([tiles, scalar], dim=1))     # (B,128)
        g = g.unsqueeze(1).expand(-1, 14, -1)
        scores = self.head(torch.cat([h, g], dim=2)).squeeze(-1)   # (B,14)
        # 掩码：只对有效候选（cand 非零）打分
        mask = cand.sum(dim=2) > 0  # (B,14) bool
        scores = scores.masked_fill(~mask, -1e9)
        return scores, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/sine/mjtrain/encoder/data.npz")
    ap.add_argument("--out", default="/home/sine/mjtrain/encoder/model.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    d = np.load(args.data)
    N = len(d["y"])
    X_t = torch.tensor(d["X_tiles"], dtype=torch.float32)
    X_s = torch.tensor(d["X_scalar"], dtype=torch.float32)
    X_c = torch.tensor(d["X_cand"], dtype=torch.float32)
    X_m = torch.tensor(d["X_candmeta"], dtype=torch.float32)
    y = torch.tensor(d["y"], dtype=torch.long)
    kinds = d["kinds"]

    # 按 kind 分层切分 90/10
    rng = np.random.RandomState(42)
    tr, va = [], []
    for kind in ("human", "selfplay"):
        idx = np.where(kinds == kind)[0]
        rng.shuffle(idx)
        n_va = max(1, int(len(idx) * 0.1))
        va.extend(idx[:n_va]); tr.extend(idx[n_va:])
    tr = torch.tensor(np.array(tr), dtype=torch.long)
    va = torch.tensor(np.array(va), dtype=torch.long)
    print("train", len(tr), "val", len(va), flush=True)

    model = Encoder()
    params = sum(p.numel() for p in model.parameters())
    print("params", params, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = 0.0
    for ep in range(args.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            scores, mask = model(X_t[idx], X_s[idx], X_c[idx], X_m[idx])
            loss = F.cross_entropy(scores, y[idx])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_correct += (scores.argmax(1) == y[idx]).sum().item()
            tot_n += len(idx)
        sched.step()

        model.eval()
        vc, vn = 0, 0
        with torch.no_grad():
            for i in range(0, len(va), args.batch):
                idx = va[i:i + args.batch]
                scores, mask = model(X_t[idx], X_s[idx], X_c[idx], X_m[idx])
                vc += (scores.argmax(1) == y[idx]).sum().item()
                vn += len(idx)
        acc = vc / vn
        print("ep%02d loss %.4f train %.4f val %.4f lr %.2e"
              % (ep, tot_loss / tot_n, tot_correct / tot_n, acc,
                 sched.get_last_lr()[0]), flush=True)
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "acc": acc,
                        "epoch": ep, "params": params}, args.out)
    print("BEST val acc %.4f saved to %s" % (best, args.out), flush=True)

    # 推理延迟基准
    model.eval()
    x = (X_t[:1], X_s[:1], X_c[:1], X_m[:1])
    for _ in range(20):
        with torch.no_grad():
            model(*x)
    t0 = time.time()
    for _ in range(1000):
        with torch.no_grad():
            model(*x)
    print("inference latency %.3f ms/sample" % ((time.time() - t0) * 1000 / 1000),
          flush=True)


if __name__ == "__main__":
    main()
