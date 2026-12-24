"""大规模价值数据提取：流式处理 + memmap 分块写盘（防内存爆炸）。

修复记录（2026-11-30）：
- 旧版用 pool.map 一次性返回全部结果，20000局×60决策点×1012×34 obs ≈ 41GB
  以 Python list 形式膨胀数倍，12进程同时持有 → 服务器内存死锁宕机
- 新版改为：
  1. 进程数默认 4（上限硬编码 6）
  2. imap_unordered 流式消费，worker 返回 numpy uint8 数组（非 list）
  3. 预分配 memmap 文件分块写盘，内存占用恒定 <2GB

用法（服务器）：
  cd /home/sine/mortal-run && /home/sine/anaconda3/bin/python extract_value_big.py \
      --dirs logs_b2 logs_b3 logs_b4 --out /home/sine/mortal-run/value_data_big.npz \
      --max-games 20000 --per-game 60 --nproc 4
"""
import argparse
import glob
import gzip
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
from libriichi.state import PlayerState

RUN = "/home/sine/mortal-run"
OBS_DIM = 1012 * 34


def process(fp, per_game):
    """返回 (obs_array[n,1012,34] uint8, ranks[n] uint8)，紧凑 numpy 格式。"""
    players = [PlayerState(i) for i in range(4)]
    scores = [25000] * 4
    samples = []
    try:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                et = ev.get("type")
                s = json.dumps(ev, ensure_ascii=False)
                for p in players:
                    try:
                        p.update(s)
                    except Exception:
                        pass
                if et == "tsumo":
                    actor = ev.get("actor")
                    try:
                        obs, mask = players[actor].encode_obs(4, False)
                        samples.append((actor, np.asarray(obs, dtype=np.uint8)))
                    except Exception:
                        pass
                elif et in ("hora", "ryukyoku"):
                    d = ev.get("deltas")
                    if d and len(d) == 4:
                        for i in range(4):
                            scores[i] += d[i]
    except Exception:
        return None
    order = sorted(range(4), key=lambda i: -scores[i])
    ranks = [0] * 4
    for r, idx in enumerate(order):
        ranks[idx] = r + 1
    if not samples:
        return None
    if len(samples) > per_game:
        idxs = np.linspace(0, len(samples) - 1, per_game).astype(int)
        samples = [samples[i] for i in idxs]
    X = np.stack([o for _, o in samples])            # (n,1012,34) uint8
    y = np.array([ranks[pid] for pid, _ in samples], dtype=np.uint8)
    return X, y


def worker(args):
    fp, per_game = args
    return process(fp, per_game)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--per-game", type=int, default=60)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=1200000)
    args = ap.parse_args()

    nproc = min(args.nproc, 6)  # 硬上限，防止内存爆炸
    files = []
    for d in args.dirs:
        files += sorted(glob.glob(os.path.join(RUN, d, "*.json.gz")))
    files = files[:args.max_games]
    print("files=%d nproc=%d per_game=%d max_samples=%d" % (
        len(files), nproc, args.per_game, args.max_samples), flush=True)

    # 预分配 memmap（磁盘文件，不占内存）
    mm_path = args.out + ".dat"
    mm = np.memmap(mm_path, dtype=np.uint8, mode="w+",
                   shape=(args.max_samples, 1012, 34))
    labels = np.zeros(args.max_samples, dtype=np.uint8)
    n = 0
    done = 0

    tasks = [(fp, args.per_game) for fp in files]
    with Pool(nproc) as pool:
        for result in pool.imap_unordered(worker, tasks, chunksize=2):
            done += 1
            if result is not None:
                X, y = result
                take = min(len(X), args.max_samples - n)
                if take > 0:
                    mm[n:n + take] = X[:take]
                    labels[n:n + take] = y[:take]
                    n += take
            if done % 500 == 0:
                print("processed %d/%d files, samples=%d" % (done, len(files), n), flush=True)
            if n >= args.max_samples:
                break

    mm.flush()
    print("collected %d samples, writing npz..." % n, flush=True)
    # 分块转 npz（避免一次性 np.array 复制）
    np.savez_compressed(args.out, X=np.asarray(mm[:n]), y=labels[:n])
    del mm
    if os.path.exists(mm_path):
        os.remove(mm_path)
    print("SAVED %s X=(%d,1012,34) rank_dist=%s" % (
        args.out, n, np.bincount(labels[:n], minlength=5).tolist()), flush=True)


if __name__ == "__main__":
    main()
