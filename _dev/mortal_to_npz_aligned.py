"""A方案标签转换：Mortal mjai 日志 → 结构化编码器 npz。

特征格式与 encoder_data.py 完全一致（X_tiles/X_scalar/X_cand/X_candmeta/y/kinds），
候选排序与生产一致（向听升序→进张降序），向听/进张由项目 mj-core 求解（node 批量）。

用法（服务器）：
  python mortal_to_npz.py --logs /home/sine/mortal-run/logs_full \
      --html /home/sine/mortal-run/雀魂友人场助手.html \
      --solve-js /home/sine/mortal-run/mj_solve.js \
      --out /home/sine/mjtrain/encoder/data_mortal.npz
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

import numpy as np

TILE_RE = re.compile(r"([1-9])([mpsz])")

HON = {"E": "1z", "S": "2z", "W": "3z", "N": "4z", "P": "5z", "F": "6z", "C": "7z"}


def norm(t):
    """mjai 牌名 → 项目牌码。"""
    if t in HON:
        return HON[t]
    if t.endswith("r"):  # 5mr → 0m
        return "0" + t[1]
    return t


def tile_idx(code):
    n = 5 if code[0] == "0" else int(code[0])
    return {"m": 0, "p": 9, "s": 18, "z": 27}[code[1]] + n - 1


def dora_of(code):
    n = 5 if code[0] == "0" else int(code[0])
    if code[1] != "z":
        return str(n % 9 + 1) + code[1]
    return str({1: 2, 2: 3, 3: 4, 4: 1, 5: 6, 6: 7, 7: 5}[n]) + "z"


SUJI_FROM_MIDDLE = {4: (1, 7), 5: (2, 8), 6: (3, 9)}
WIND_MAP = {"東": 0, "南": 1, "西": 2, "北": 3}
BAKAZE = {1: "東", 2: "南", 3: "西", 4: "北"}


def parse_game(lines):
    """返回决策样本列表：dict(hand14, discard, rivers, riichi, melds, dora_ind,
    bakaze, self_wind, kyoku, remaining, own_river_len)。"""
    samples = []
    hands, rivers, riichi, melds = [[] for _ in range(4)], [[] for _ in range(4)], [False] * 4, [0] * 4
    dora_ind, kyoku, oya = [], 1, 0
    wall = 136
    pending = None

    for ev in lines:
        t = ev.get("type")
        if t == "start_kyoku":
            hands = [[norm(x) for x in h] for h in ev["tehais"]]
            rivers, riichi, melds = [[] for _ in range(4)], [False] * 4, [0] * 4
            dora_ind = [norm(ev["dora_marker"])]
            kyoku, oya = ev.get("kyoku", 1), ev.get("oya", 0)
            wall = 136 - 52 - 14  # 起手 70 张可摸牌墙
            pending = None
        elif t == "tsumo":
            who, tile = ev["actor"], norm(ev["pai"])
            if 0 <= who < 4:
                if tile in hands[who]:
                    hands[who].remove(tile)
                hands[who].append(tile)
                wall -= 1
            pending = (who, tile)
        elif t == "dahai":
            who, tile = ev["actor"], norm(ev["pai"])
            if 0 <= who < 4 and len(hands[who]) == 14 and tile in hands[who]:
                dealer = oya
                my_wind = (dealer - who) % 4
                samples.append({
                    "hand": list(hands[who]),
                    "discard": tile,
                    "rivers": [list(r) for r in rivers],
                    "riichi": list(riichi),
                    "melds": melds[who],
                    "dora_ind": list(dora_ind),
                    "bakaze": BAKAZE.get(((kyoku - 1) % 4) + 1, "東"),
                    "self_wind": BAKAZE[(my_wind % 4) + 1],
                    "remaining": max(wall, 0),
                    "own": who,
                })
            if 0 <= who < 4:
                if tile in hands[who]:
                    hands[who].remove(tile)
                rivers[who].append(tile)
            pending = None
        elif t == "reach":
            if 0 <= ev.get("actor", -1) < 4:
                riichi[ev["actor"]] = True
        elif t == "dora":
            dora_ind.append(norm(ev.get("dora_marker", "")))
        elif t in ("pon", "chi", "daiminkan"):
            who = ev.get("actor", 0)
            called = norm(ev["called_tile"]) if ev.get("called_tile") else None
            for c in ev.get("tiles", []):
                c = norm(c)
                if c == called:
                    continue
                if c in hands[who]:
                    hands[who].remove(c)
            melds[who] += 1
            pending = None
        elif t == "ankan":
            who = ev.get("actor", 0)
            for c in ev.get("tiles", []):
                c = norm(c)
                if c in hands[who]:
                    hands[who].remove(c)
            melds[who] += 1
            pending = None
        elif t == "kakan":
            who = ev.get("actor", 0)
            c = norm(ev.get("called_tile", ""))
            if c in hands[who]:
                hands[who].remove(c)
            pending = None
        elif t in ("hora", "ryukyoku"):
            pending = None
    return samples


def safety_sets(s):
    """现物/筋/两筋 并集 + 对所有立直家共同安全。"""
    genb, suji, dbl, common_pools = set(), set(), set(), []
    for seat, on in enumerate(s["riichi"]):
        if not on or seat == s["own"]:
            continue
        river = s["rivers"][seat]
        g = set(river)
        su, db = set(), set()
        for tile in river:
            if tile.endswith("z"):
                continue
            n = 5 if tile[0] == "0" else int(tile[0])
            for side in SUJI_FROM_MIDDLE.get(n, ()):
                code = str(side) + tile[1]
                if code not in g:
                    su.add(code)
        for suit in "mps":
            for mid in (4, 5, 6):
                if str(mid - 3) + suit in river and str(mid + 3) + suit in river:
                    code = str(mid) + suit
                    if code not in river:
                        db.add(code)
        genb |= g
        suji |= su
        dbl |= db
        common_pools.append(g | su | db)
    common = set.intersection(*common_pools) if common_pools else set()
    return genb, suji, dbl, common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--html", required=True)
    ap.add_argument("--solve-js", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-files", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.logs, "*.json.gz")))
    if args.max_files:
        files = files[:args.max_files]
    print("log files:", len(files), flush=True)

    samples = []
    for i, f in enumerate(files):
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                lines = [json.loads(l) for l in fh if l.strip()]
            samples.extend(parse_game(lines))
        except Exception as ex:
            print("skip", f, str(ex)[:80], flush=True)
        if (i + 1) % 200 == 0:
            print("parsed %d/%d files, samples=%d" % (i + 1, len(files), len(samples)), flush=True)
    print("total decisions:", len(samples), flush=True)

    # 批量求解向听/进张（mj-core 语义与生产一致）
    hands_str = ["".join(s["hand"]) for s in samples]
    solve = []
    CHUNK = 20000
    for i in range(0, len(samples), CHUNK):
        chunk = hands_str[i:i + CHUNK]
        inp = "\n".join(json.dumps({"hand": h}) for h in chunk)
        p = subprocess.run(
            ["node", args.solve_js, args.html],
            input=inp.encode(), capture_output=True, timeout=1800)
        if p.returncode != 0:
            raise RuntimeError("node solve failed: " + p.stderr.decode()[:300])
        out = [json.loads(l) for l in p.stdout.decode().splitlines() if l.strip()]
        if len(out) != len(chunk):
            raise RuntimeError("solve output mismatch %d vs %d" % (len(out), len(chunk)))
        solve.extend(out)
        if (i // CHUNK) % 10 == 0:
            print("solved %d/%d" % (min(i + CHUNK, len(samples)), len(samples)), flush=True)

    X_t, X_s, X_c, X_m, y, kinds = [], [], [], [], [], []
    bad = 0
    for s, sv in zip(samples, solve):
        if not sv.get("ok"):
            bad += 1
            continue
        # 候选：按 mj-core discards 排序（向听升→进张降），去重牌码
        order = [(d["tile"], d["shanten"], d["ukeireTotal"]) for d in sv["discards"]]
        by_idx = {d: (sh, uk) for d, sh, uk in order}
        # 手牌去重成候选牌码（保持 solver 顺序）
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
        sc[1] = max(0, 70 - river_total) / 136  # 生产口径：70 - 全部牌河
        sc[2] = 0.0  # 生产不可判自家立直，恒0
        sc[3] = min(s["melds"], 4) / 4
        for i2, t in enumerate(s["dora_ind"][:4]):
            sc[4 + i2] = tile_idx(t) / 33
        sc[8 + WIND_MAP["東"]] = 1   # 生产不可读场风/自风，恒东东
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
            cand_meta[slot, 2] = 1.0 if t in {tile_idx(x) for x in dora_tiles} else 0.0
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


if __name__ == "__main__":
    main()
