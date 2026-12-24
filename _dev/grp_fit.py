# GRP (Global Reward Prediction) — Suphx/Mortal 风格期望点差分适应度
# 用法（服务器 CPU）: python grp_fit.py --evo /home/sine/mjtrain/evo --out /home/sine/mjtrain/grp_model.pt
# 1) 从 gen*/games.shard*.jsonl 构建 (局面->终局得分) 数据集
# 2) 训练小型 MLP Φ
# 3) 用 Φ 差分重算各代各策略适应度，与旧手工权重适应度对比
import argparse, glob, json, os, random

import numpy as np
import torch
import torch.nn as nn

PK = ["attack", "defense", "riichi", "meld", "big_hand", "dora", "risk", "speed"]


def load_games(evo_dir):
    games = []
    for path in sorted(glob.glob(os.path.join(evo_dir, "gen*", "games.shard*.jsonl"))):
        if path.endswith(".events.jsonl") or path.endswith(".summary.json"):
            continue
        gen = os.path.basename(os.path.dirname(path))
        cur = None
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "res" not in d or "seats" not in d or "profiles" not in d:
                continue
            if d.get("round", 0) == 0:
                cur = {"gen": gen, "rows": []}
            if cur is not None:
                cur["rows"].append(d)
                # 终局判定：round>=7 且无流局续打（carry_sticks 缺省即结束）
                if d["round"] >= 7 and "carry_sticks" not in d.get("res", {}):
                    games.append(cur)
                    cur = None
        if cur is not None and len(cur["rows"]) >= 2 and cur["rows"][-1]["round"] >= 7:
            games.append(cur)
    return games


def seat_features(row, s):
    res = row["res"]
    sc = res["scores"]
    prof = row["profiles"]
    seats = row["seats"]
    me = prof[seats[s]]
    opp = [prof[seats[t]] for t in range(4) if t != s]
    f = [row["round"] / 8.0]
    f += [sc[s] / 30000.0]
    f += [sc[t] / 30000.0 for t in range(4) if t != s]
    f += [me[k] for k in PK]
    f += [sum(o[k] for o in opp) / 3.0 for k in PK]
    f += [float(s in res.get("riichi_seats", []))]
    f += [len(res.get("riichi_seats", []))]
    f += [res.get("meld_count", [0] * 4)[s]]
    f += [res.get("turns", 0) / 100.0]
    w = res.get("winner")
    f += [1.0 if w == s else 0.0]
    return f


def build_dataset(games):
    X, Y, meta = [], [], []
    for g in games:
        rows = g["rows"]
        final = rows[-1]["res"]["scores"]
        for row in rows:
            for s in range(4):
                X.append(seat_features(row, s))
                Y.append(final[s] / 30000.0)
                meta.append((g["gen"], row["seats"][s], row["profiles"][row["seats"][s]]))
    return np.array(X, np.float32), np.array(Y, np.float32), meta


class Phi(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(X, Y, epochs=60, lr=1e-3, seed=7):
    torch.manual_seed(seed)
    n = len(X)
    idx = np.random.RandomState(seed).permutation(n)
    tr, va = idx[: int(n * 0.9)], idx[int(n * 0.9):]
    xt, yt = torch.from_numpy(X[tr]), torch.from_numpy(Y[tr])
    xv, yv = torch.from_numpy(X[va]), torch.from_numpy(Y[va])
    model = Phi(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.MSELoss()
    bs = 512
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(0, len(xt), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(xt[j]), yt[j])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xv), yv).item()
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep:3d} train {tot/len(xt):.5f} val {vl:.5f}")
    return model


def grp_fitness(model, games):
    """Φ差分：每个 hanchan 每座位的 reward = Φ(末) - Φ(初)，按策略名聚合"""
    model.eval()
    agg = {}
    with torch.no_grad():
        for g in games:
            rows = g["rows"]
            for s in range(4):
                f0 = torch.from_numpy(np.array([seat_features(rows[0], s)], np.float32))
                f1 = torch.from_numpy(np.array([seat_features(rows[-1], s)], np.float32))
                r = (model(f1) - model(f0)).item() * 30000
                name = rows[0]["seats"][s]
                agg.setdefault(g["gen"], {}).setdefault(name, []).append(r)
    out = {}
    for gen, d in agg.items():
        out[gen] = {k: float(np.mean(v)) for k, v in d.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evo", default="/home/sine/mjtrain/evo")
    ap.add_argument("--out", default="/home/sine/mjtrain/grp_model.pt")
    args = ap.parse_args()
    games = load_games(args.evo)
    print("games:", len(games))
    X, Y, _ = build_dataset(games)
    print("samples:", len(X), "dim:", X.shape[1])
    model = train(X, Y)
    torch.save({"state": model.state_dict(), "dim": X.shape[1], "pk": PK}, args.out)
    print("saved", args.out)
    fit = grp_fitness(model, games)
    # 与旧手工适应度对比
    old = {}
    for line in open(os.path.join(args.evo, "evolution.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        old["gen%02d" % d["gen"]] = d["fitness"]
    print("\ngen | GRP期望点差分(净点) | 旧手工适应度")
    for gen in sorted(fit):
        gf = fit[gen]
        of = old.get(gen, {})
        line = " | ".join(
            f"{k}: grp {gf[k]:+7.0f}  old {of.get(k, float('nan')):+.3f}"
            for k in ["甲", "乙", "丙", "丁"] if k in gf
        )
        print(gen, "|", line)
    # 秩相关粗检
    import itertools
    agree = tot = 0
    for gen in fit:
        ks = [k for k in ["甲", "乙", "丙", "丁"] if k in fit[gen] and k in old.get(gen, {})]
        for a, b in itertools.combinations(ks, 2):
            tot += 1
            g = fit[gen][a] > fit[gen][b]
            o = old[gen][a] > old[gen][b]
            agree += g == o
    print(f"\npairwise rank agreement: {agree}/{tot} = {agree/max(tot,1):.2%}")


if __name__ == "__main__":
    main()
