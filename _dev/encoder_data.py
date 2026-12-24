"""结构化编码器数据转换：prompt 文本 → 张量特征 + 动作标签。

输入: mixed-v3.jsonl (45,378 条)
输出: /home/sine/mjtrain/encoder/data.npz
  X_tiles   (N, 34) uint8      手牌计数（含副露折算）
  X_scalar  (N, 24) float32    标量特征
  X_cand    (N, 14, 34) uint8  候选动作牌 one-hot（A-N 固定槽位）
  X_candmeta(N, 14, 4) float32 候选进张数/向听等
  y         (N,) int64         正确动作槽位 0-13
  kinds     (N,)               数据来源标记

标量特征(24维):
  0 向听数 1 剩余牌 2 是否立直家 3 我方副露组数
  4-7 宝牌指示牌计数(归一化) 8-11 场风/自风 one-hot(4)
  12 牌河长度(自己) 13 现物数 14 筋数 15 两筋数
  16 共同安全牌数 17 候选数 18 手牌数
  19-23 预留
"""
import json
import re
import numpy as np

TILE_RE = re.compile(r"([1-9])([mpsz])")


def tile_idx(code):
    """牌码 → 0-33"""
    m = TILE_RE.fullmatch(code)
    if not m:
        return None
    n, suit = int(m.group(1)), m.group(2)
    base = {"m": 0, "p": 9, "s": 18, "z": 27}[suit]
    return base + n - 1


def parse_tiles(s):
    out = []
    for m in TILE_RE.finditer(s or ""):
        i = tile_idx(m.group(0))
        if i is not None:
            out.append(i)
    return out


def parse_prompt(p):
    d = {}
    lines = p.splitlines()
    # 手牌
    m = re.search(r"手牌\((\d+)张\)：(.+)", p)
    d["hand"] = parse_tiles(m.group(2)) if m else []
    d["hand_n"] = int(m.group(1)) if m else 0
    # 向听
    m = re.search(r"当前向听：(\d+)", p)
    d["shanten"] = int(m.group(1)) if m else 4
    # 候选 A=牌（进张信息）
    cands = []
    for line in lines:
        m = re.match(r"^([A-N])=([1-9][mpsz])", line)
        if m:
            t = tile_idx(m.group(2))
            if t is None:
                continue
            sh = re.search(r"(\d+)向听", line)
            jin = re.search(r"(\d+)张进张", line)
            cands.append({"slot": ord(m.group(1)) - 65, "tile": t,
                          "shanten": int(sh.group(1)) if sh else d["shanten"],
                          "jin": int(jin.group(1)) if jin else 0})
    d["cands"] = cands
    # 标量字段
    m = re.search(r"remaining：(\d+)", p)
    d["remaining"] = int(m.group(1)) if m else 70
    m = re.search(r"我方副露：(\d+)组", p)
    d["melds"] = int(m.group(1)) if m else 0
    d["riichi"] = 1 if "立直家：" in p else 0
    m = re.search(r"宝牌指示牌：(.+)", p)
    d["dora_ind"] = parse_tiles(m.group(1)) if m else []
    m = re.search(r"dora_tiles：(.+)", p)
    d["dora"] = parse_tiles(m.group(1)) if m else []
    m = re.search(r"round：(\S+)", p)
    d["round"] = m.group(1) if m else "東"
    m = re.search(r"self_wind：(\S+)", p)
    d["wind"] = m.group(1) if m else "東"
    for key, pat in [("genbutsu", r"现物对\S+：(.+)"),
                     ("suji", r"筋对\S+：(.+)"),
                     ("suji2", r"两筋对\S+：(.+)"),
                     ("common", r"对所有立直家共同安全：(.+)"),
                     ("river", r"对\S+牌河：(.+)")]:
        m = re.search(pat, p)
        d[key] = parse_tiles(m.group(1)) if m else []
    return d


def encode(d):
    tiles = np.zeros(34, dtype=np.uint8)
    for t in d["hand"]:
        if t < 34:
            tiles[t] += 1
    sc = np.zeros(24, dtype=np.float32)
    sc[0] = min(d["shanten"], 6) / 6
    sc[1] = d["remaining"] / 136
    sc[2] = d["riichi"]
    sc[3] = min(d["melds"], 4) / 4
    for i, t in enumerate(d["dora_ind"][:4]):
        sc[4 + i] = t / 33
    wind_map = {"東": 0, "南": 1, "西": 2, "北": 3}
    sc[8 + wind_map.get(d["round"], 0)] = 1
    sc[12 + wind_map.get(d["wind"], 0)] = 1
    # 注意 12-15 用于安全牌数量，改用 16-19
    sc[16] = min(len(d["river"]), 30) / 30
    sc[17] = min(len(d["genbutsu"]), 34) / 34
    sc[18] = min(len(d["suji"]), 34) / 34
    sc[19] = min(len(d["suji2"]), 34) / 34
    sc[20] = min(len(d["common"]), 34) / 34
    sc[21] = len(d["cands"]) / 14
    sc[22] = d["hand_n"] / 14
    cand_tiles = np.zeros((14, 34), dtype=np.uint8)
    cand_meta = np.zeros((14, 4), dtype=np.float32)
    for c in d["cands"]:
        s, t = c["slot"], c["tile"]
        if 0 <= s < 14:
            cand_tiles[s, t] = 1
            cand_meta[s, 0] = c["jin"] / 70
            cand_meta[s, 1] = min(c["shanten"], 6) / 6
            cand_meta[s, 2] = 1 if t in d["dora"] else 0
            cand_meta[s, 3] = 1 if t in d["common"] else 0
    return tiles, sc, cand_tiles, cand_meta


def main():
    src = "/home/sine/mjtrain/data/mixed-v3.jsonl"
    out = "/home/sine/mjtrain/encoder/data.npz"
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    X_t, X_s, X_c, X_m, y, kinds = [], [], [], [], [], []
    bad = 0
    for line in open(src, encoding="utf-8"):
        try:
            r = json.loads(line)
            d = parse_prompt(r["prompt"])
            letter = r.get("letter", "")
            if not letter or letter < "A" or letter > "N":
                bad += 1
                continue
            label = ord(letter) - 65
            if label >= len(d["cands"]):
                # 标签不在候选里，跳过
                bad += 1
                continue
            t, s, c, m = encode(d)
            X_t.append(t); X_s.append(s); X_c.append(c); X_m.append(m)
            y.append(label); kinds.append(r.get("kind", "?"))
        except Exception:
            bad += 1
    np.savez_compressed(out,
                        X_tiles=np.stack(X_t), X_scalar=np.stack(X_s),
                        X_cand=np.stack(X_c), X_candmeta=np.stack(X_m),
                        y=np.array(y, dtype=np.int64),
                        kinds=np.array(kinds))
    print("saved", out, "samples", len(y), "bad", bad)
    from collections import Counter
    print("kinds", dict(Counter(kinds)))
    print("shapes", np.stack(X_t).shape, np.stack(X_s).shape,
          np.stack(X_c).shape, np.stack(X_m).shape)


if __name__ == "__main__":
    main()
