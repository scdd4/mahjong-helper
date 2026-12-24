"""结构化编码器训练 v2：支持 Mortal 强标签数据 + 人类基准对照评测。

- 训练数据: data_mortal.npz（Mortal 首选弃牌标签）
- 验证集: 训练数据内 10%（与 Mortal 一致率）
- 对照评测: 旧人类基准 data.npz 的 val（与旧 56% 可比）
架构与 train_encoder.py 完全一致，保证对比公平。
"""
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_encoder import Encoder


def load_npz(path):
    d = np.load(path)
    return (torch.tensor(d["X_tiles"], dtype=torch.float32),
            torch.tensor(d["X_scalar"], dtype=torch.float32),
            torch.tensor(d["X_cand"], dtype=torch.float32),
            torch.tensor(d["X_candmeta"], dtype=torch.float32),
            torch.tensor(d["y"], dtype=torch.long),
            d["kinds"])


def evaluate(model, X, y, idx, batch=2048):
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
    ap.add_argument("--data", default="/home/sine/mjtrain/encoder/data_mortal.npz")
    ap.add_argument("--human-eval", default="/home/sine/mjtrain/encoder/data.npz")
    ap.add_argument("--out", default="/home/sine/mjtrain/encoder/model_mortal.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    Xt, Xs, Xc, Xm, y, kinds = load_npz(args.data)
    N = len(y)
    rng = np.random.RandomState(42)
    idx = np.arange(N)
    rng.shuffle(idx)
    n_va = int(N * 0.1)
    va = torch.tensor(idx[:n_va], dtype=torch.long)
    tr = torch.tensor(idx[n_va:], dtype=torch.long)
    print("train", len(tr), "val", len(va), "kinds",
          dict(zip(*np.unique(kinds, return_counts=True))), flush=True)

    X = (Xt, Xs, Xc, Xm)
    dev = torch.device(args.device)
    X = tuple(t.to(dev) for t in X)
    y = y.to(dev)
    tr, va = tr.to(dev), va.to(dev)

    model = Encoder().to(dev)
    params = sum(p.numel() for p in model.parameters())
    print("params", params, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = 0.0
    for ep in range(args.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            scores, _ = model(X[0][b], X[1][b], X[2][b], X[3][b])
            loss = F.cross_entropy(scores, y[b])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * len(b)
            tot_correct += (scores.argmax(1) == y[b]).sum().item()
            tot_n += len(b)
        sched.step()
        acc = evaluate(model, X, y, va)
        print("ep%02d loss %.4f train %.4f val(mortal) %.4f lr %.2e"
              % (ep, tot_loss / tot_n, tot_correct / tot_n, acc,
                 sched.get_last_lr()[0]), flush=True)
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "acc": acc,
                        "epoch": ep, "params": params}, args.out)
    print("BEST mortal-agreement val acc %.4f saved to %s" % (best, args.out), flush=True)

    # 人类基准对照（与旧编码器 56% 可比）
    try:
        Ht, Hs, Hc, Hm, Hy, Hk = load_npz(args.human_eval)
        H = tuple(t.to(dev) for t in (Ht, Hs, Hc, Hm))
        Hy = Hy.to(dev)
        hidx = torch.arange(len(Hy), device=dev)
        model.load_state_dict(torch.load(args.out, map_location=dev)["model"])
        hacc = evaluate(model, H, Hy, hidx)
        print("HUMAN-BENCH acc %.4f (旧编码器 0.56 对照)" % hacc, flush=True)
    except Exception as ex:
        print("human eval failed:", str(ex)[:200], flush=True)

    # 推理延迟（CPU，生产环境）
    model.eval().to("cpu")
    cpuX = tuple(t.cpu()[:1] for t in (Xt, Xs, Xc, Xm))
    for _ in range(20):
        with torch.no_grad():
            model(*cpuX)
    t0 = time.time()
    for _ in range(1000):
        with torch.no_grad():
            model(*cpuX)
    print("inference latency %.3f ms/sample (CPU)" % ((time.time() - t0)), flush=True)


if __name__ == "__main__":
    main()
