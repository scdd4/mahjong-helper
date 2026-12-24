"""并行版标签转换：node mj-core 求解改为多线程 subprocess 池。

用法: python mortal_to_npz_par.py --logs DIR --out NPZ [--workers 8] [--html H] [--solve-js S]
其余特征逻辑与 mortal_to_npz_aligned.py 完全一致（直接 exec 复用其解析函数）。
"""
import argparse
import glob
import gzip
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--html", default="/home/sine/mortal-run/雀魂友人场助手.html")
ap.add_argument("--solve-js", default="/home/sine/mortal-run/mj_solve.js")
ap.add_argument("--workers", type=int, default=8)
args = ap.parse_args()

# 复用对齐版脚本的特征函数（跳过其 main）
ALIGN = "/home/sine/mortal-run/mortal_to_npz_aligned.py"
with open(ALIGN, encoding="utf-8") as f:
    _src = f.read()
_g = {"__name__": "align_lib"}
exec(compile(_src, ALIGN, "exec"), _g)
norm = _g["norm"]
tile_idx = _g["tile_idx"]
dora_of = _g["dora_of"]
WIND_MAP = _g["WIND_MAP"]
BAKAZE = _g["BAKAZE"]
parse_game = _g["parse_game"]
safety_sets = _g["safety_sets"]

files = sorted(glob.glob(os.path.join(args.logs, "*.json.gz")))
print("logs", args.logs, "files", len(files), flush=True)
samples = []
for i, f in enumerate(files):
    try:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            lines = [json.loads(l) for l in fh if l.strip()]
        samples.extend(parse_game(lines))
    except Exception as ex:
        print("skip", f, str(ex)[:80], flush=True)
    if (i + 1) % 500 == 0:
        print("parsed %d/%d files, samples=%d" % (i + 1, len(files), len(samples)), flush=True)
print("total decisions:", len(samples), flush=True)

hands_str = ["".join(s["hand"]) for s in samples]
CHUNK = 20000
chunks = [hands_str[i:i + CHUNK] for i in range(0, len(samples), CHUNK)]


def solve_chunk(chunk):
    inp = "\n".join(json.dumps({"hand": h}) for h in chunk)
    p = subprocess.run(["node", args.solve_js, args.html],
                       input=inp.encode(), capture_output=True, timeout=3600)
    if p.returncode != 0:
        raise RuntimeError("node solve failed: " + p.stderr.decode()[:300])
    out = [json.loads(l) for l in p.stdout.decode().splitlines() if l.strip()]
    if len(out) != len(chunk):
        raise RuntimeError("solve output mismatch %d vs %d" % (len(out), len(chunk)))
    return out


solve = []
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    futs = [pool.submit(solve_chunk, ch) for ch in chunks]
    for j, fut in enumerate(futs):
        solve.extend(fut.result())
        if j % 10 == 0:
            print("solved chunk %d/%d" % (j + 1, len(chunks)), flush=True)
print("all solved", flush=True)

X_t, X_s, X_c, X_m, y, kinds = [], [], [], [], [], []
bad = 0
for s, sv in zip(samples, solve):
    if not sv.get("ok"):
        bad += 1
        continue
    order = [(d["tile"], d["shanten"], d["ukeireTotal"]) for d in sv["discards"]]
    by_idx = {d: (sh, uk) for d, sh, uk in order}
    hand_idx = [tile_idx(t) for t in s["hand"]]
    cands = []
    for d, sh, uk in order:
        if d in hand_idx and d not in cands:
            cands.append(d)
    for t in hand_idx:
        if t not in cands:
            cands.append(t)
    cands = cands[:14]
    lab = tile_idx(s["discard"])
    if lab not in cands:
        bad += 1
        continue
    genb, suji, dbl, common = safety_sets(s)
    dora_tiles = {dora_of(t) for t in s["dora_ind"]}

    tiles = np.zeros(34, dtype=np.uint8)
    for t in hand_idx:
        tiles[t] += 1
    sc = np.zeros(24, dtype=np.float32)
    sc[0] = min(sv["shanten"], 6) / 6
    river_total = sum(len(s["rivers"][i4]) for i4 in range(4))
    sc[1] = max(0, 70 - river_total) / 136
    sc[2] = 0.0
    sc[3] = min(s["melds"], 4) / 4
    for i2, t in enumerate(s["dora_ind"][:4]):
        sc[4 + i2] = tile_idx(t) / 33
    sc[8 + WIND_MAP["東"]] = 1
    sc[12 + WIND_MAP["東"]] = 1
    rlen = max((len(s["rivers"][i3]) for i3 in range(4)
                if s["riichi"][i3] and i3 != s["own"]), default=0)
    sc[16] = min(rlen, 30) / 30
    sc[17] = min(len(genb), 34) / 34
    sc[18] = min(len(suji), 34) / 34
    sc[19] = min(len(dbl), 34) / 34
    sc[20] = min(len(common), 34) / 34
    sc[21] = len(cands) / 14
    sc[22] = len(s["hand"]) / 14
    cand_tiles = np.zeros((14, 34), dtype=np.uint8)
    cand_meta = np.zeros((14, 4), dtype=np.float32)
    for slot, t in enumerate(cands):
        cand_tiles[slot, t] = 1
        sh, uk = by_idx.get(t, (sv["shanten"], 0))
        cand_meta[slot, 0] = uk / 70
        cand_meta[slot, 1] = min(sh, 6) / 6
        cand_meta[slot, 2] = 1.0 if t in dora_tiles else 0.0
        cand_meta[slot, 3] = 1.0 if t in {tile_idx(x) for x in common} else 0.0
    X_t.append(tiles); X_s.append(sc); X_c.append(cand_tiles); X_m.append(cand_meta)
    y.append(cands.index(lab)); kinds.append("mortal")

os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez_compressed(args.out,
                    X_tiles=np.stack(X_t), X_scalar=np.stack(X_s),
                    X_cand=np.stack(X_c), X_candmeta=np.stack(X_m),
                    y=np.array(y, dtype=np.int64),
                    kinds=np.array(kinds))
print("saved", args.out, "samples", len(y), "bad", bad, flush=True)
print("label dist:", dict(sorted(Counter(y).items())), flush=True)
print("CONVERT_DONE", flush=True)
