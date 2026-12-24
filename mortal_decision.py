"""Mortal 蒸馏编码器决策：纯 numpy 前向，本地毫秒级，无 API 依赖。

特征构造与训练转换器 _dev/mortal_to_npz.py 完全同语义：
候选排序来自 mj-core discards（向听升→进张降），安全集/宝牌/场况标量同一套公式。
模型权重 model_mortal_np.npz（Mortal 蒸馏，64k 局去重训练，未见状态一致率 73.4%；
旧版 98.7% 为跨局重复状态泄漏虚高，已废弃）。

仅覆盖门清摸切弃牌决策；副露手牌、未核验手牌不适用（明确报错，不静默降级）。
"""
from pathlib import Path

import numpy as np

from desktop_runtime import tile_index

ROOT = Path(__file__).resolve().parent
_WEIGHTS = None

SUJI_FROM_MIDDLE = {4: (1, 7), 5: (2, 8), 6: (3, 9)}
WIND_MAP = {"東": 0, "南": 1, "西": 2, "北": 3}


def model_accuracy():
    w = _load()
    return float(w["_acc"][0]) if "_acc" in w else None


def _load():
    global _WEIGHTS
    if _WEIGHTS is None:
        d = np.load(ROOT / "model_mortal_np.npz")
        _WEIGHTS = {k: np.ascontiguousarray(d[k]) for k in d.files}
    return _WEIGHTS


def _dora_of(code):
    n = 5 if code[0] == "0" else int(code[0])
    if code[1] != "z":
        return str(n % 9 + 1) + code[1]
    return str({1: 2, 2: 3, 3: 4, 4: 1, 5: 6, 6: 7, 7: 5}[n]) + "z"


def _safety_sets(riichi_seats, rivers):
    """现物/筋/两筋并集 + 对所有立直家共同安全（与训练转换器同式）。"""
    genb, suji, dbl, common_pools = set(), set(), set(), []
    for seat in riichi_seats:
        if seat == "own":
            continue
        river = rivers.get(seat) or []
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


def _conv1d(W, b, x):
    """Conv1d padding=1：x (14,Cin) → (14,Cout)，ReLU 由调用方施加。
    torch 语义：out[t] = Σ_k W[:,:,k] · xpad[t+k]，xpad 左右各补一行零。"""
    xp = np.pad(x, ((1, 1), (0, 0)))
    k = W.shape[2]
    out = np.full((x.shape[0], W.shape[0]), b, dtype=np.float32)
    for i in range(k):
        out = out + xp[i: i + x.shape[0]] @ W[:, :, i].T
    return out


def _forward(W, tiles, scalar, cand, candmeta):
    hand_rep = np.repeat(tiles[None, :], 14, 0)
    x = np.concatenate([hand_rep, cand, candmeta], axis=1)  # (14,72)
    h = np.maximum(_conv1d(W["conv.0.weight"], W["conv.0.bias"], x), 0)
    h = np.maximum(_conv1d(W["conv.2.weight"], W["conv.2.bias"], h), 0)
    g = np.maximum(W["global_mlp.0.weight"] @ np.concatenate([tiles, scalar]) + W["global_mlp.0.bias"], 0)
    g = np.maximum(W["global_mlp.2.weight"] @ g + W["global_mlp.2.bias"], 0)
    z = np.concatenate([h, np.repeat(g[None, :], 14, 0)], axis=1)
    z = np.maximum(z @ W["head.0.weight"].T + W["head.0.bias"], 0)
    scores = (z @ W["head.2.weight"].T + W["head.2.bias"])[:, 0]
    mask = cand.sum(axis=1) > 0
    scores = np.where(mask, scores, -1e9)
    return scores, mask


def build_features(codes, calculations, local):
    """场景 → 编码器张量。返回 (tiles, scalar, cand, candmeta, cand_idx) 或 None。"""
    hand_idx = [tile_index(t) for t in codes]
    discards = calculations.get("discards_all") or calculations.get("candidates") or []
    # mj-core 候选顺序（向听升→进张降）；compact 已带 tile/shanten/ukeire
    order = []
    for item in discards:
        try:
            order.append((tile_index(item["tile"]), int(item["shanten"]),
                          int(item.get("ukeire") or 0)))
        except (KeyError, ValueError, TypeError):
            continue
    by_idx = {d: (sh, uk) for d, sh, uk in order}
    cands = []
    for d, _, _ in order:
        if d in hand_idx and d not in cands:
            cands.append(d)
    for t in hand_idx:
        if t not in cands:
            cands.append(t)
    cands = cands[:14]
    if not cands:
        return None

    rivers = {seat: [t.get("name") for t in items if isinstance(t, dict) and t.get("name")]
              for seat, items in (local.get("rivers") or {}).items()}
    riichi_seats = [seat for seat, v in (local.get("riichi") or {}).items() if v]
    genb, suji, dbl, common = _safety_sets(riichi_seats, rivers)
    dora_ind = [t for t in (local.get("dora_indicators") or []) if isinstance(t, str)]
    dora_tiles = {_dora_of(t) for t in dora_ind}
    own_melds = ((local.get("melds") or {}).get("own") or {}).get("groups") or []
    river_total = sum(len(v) for v in rivers.values())
    remaining = max(0, 70 - river_total)  # 牌墙近似：起手70减去全部牌河张数

    tiles = np.zeros(34, dtype=np.float32)
    for t in hand_idx:
        tiles[t] += 1
    sc = np.zeros(24, dtype=np.float32)
    sc[0] = min(int(calculations.get("shanten") or 0), 6) / 6
    sc[1] = remaining / 136
    sc[2] = 0.0  # 自家立直视觉不可判，恒 0（立直后强制摸切，编码器不改变行为）
    sc[3] = min(len(own_melds), 4) / 4
    for i2, t in enumerate(dora_ind[:4]):
        try:
            sc[4 + i2] = tile_index(t) / 33
        except ValueError:
            pass
    meta = local.get("metadata") or {}
    bakaze = meta.get("round") if meta.get("round") in WIND_MAP else "東"
    self_wind = meta.get("self_wind") if meta.get("self_wind") in WIND_MAP else "東"
    sc[8 + WIND_MAP[bakaze]] = 1
    sc[12 + WIND_MAP[self_wind]] = 1
    rlen = max((len(rivers.get(s, [])) for s in riichi_seats if s != "own"), default=0)
    sc[16] = min(rlen, 30) / 30
    sc[17] = min(len(genb), 34) / 34
    sc[18] = min(len(suji), 34) / 34
    sc[19] = min(len(dbl), 34) / 34
    sc[20] = min(len(common), 34) / 34
    sc[21] = len(cands) / 14
    sc[22] = len(codes) / 14

    cand_tiles = np.zeros((14, 34), dtype=np.float32)
    cand_meta = np.zeros((14, 4), dtype=np.float32)
    common_idx = {tile_index(x) for x in common if x}
    dora_idx = {tile_index(x) for x in dora_tiles if x}
    for slot, t in enumerate(cands):
        cand_tiles[slot, t] = 1
        sh, uk = by_idx.get(t, (int(calculations.get("shanten") or 0), 0))
        cand_meta[slot, 0] = uk / 70
        cand_meta[slot, 1] = min(sh, 6) / 6
        cand_meta[slot, 2] = 1.0 if t in dora_idx else 0.0
        cand_meta[slot, 3] = 1.0 if t in common_idx else 0.0
    return tiles, sc, cand_tiles, cand_meta, cands


def _index_to_code(index):
    if index < 27:
        return str(index % 9 + 1) + "mps"[index // 9]
    return str(index - 26) + "z"


def _softmax(scores):
    s = scores - scores.max()
    e = np.exp(s)
    return e / e.sum()


def decide(local, exact, progress=None):
    """门清 14 张摸切决策；返回与现有 result 结构兼容的 dict。"""
    import time
    started = time.perf_counter()
    hand = local.get("hand") or {}
    codes = [t["name"] for t in hand.get("tiles", [])]
    notes = list(hand.get("warnings") or [])
    hand_source = "本地核验" if hand.get("reliable") else "本地候选，未核验"
    if not hand.get("reliable"):
        notes.append("自家手牌尚未通过本地核验，决策仅可作条件参考")
    if exact and exact.get("win"):
        strategy = {"stance": "Mortal蒸馏",
                    "recommendation": {"action": "和牌", "tile": None,
                                       "reason": "本地核算确认已和牌形，直接和牌"},
                    "offense": "", "defense": "", "alternatives": [],
                    "next_turn_plan": [], "call_plan": "", "placement": "",
                    "next_discard": "", "uncertainties": notes, "confidence": "high"}
        observed = {"hand": codes, "round": None, "self_wind": None, "remaining": None,
                    "scores": {}, "dora_indicators": local.get("dora_indicators") or [],
                    "dora_tiles": [], "riichi": local.get("riichi") or {}, "rivers": {}, "melds": {}}
        elapsed = round(time.perf_counter() - started, 3)
        return {"report": {"observed": observed, "strategy": strategy},
                "hand_source": hand_source, "vision_uncertainties": notes,
                "thinking_stages": {"mortal": "on"}, "elapsed_seconds": elapsed,
                "stage_seconds": {"mortal": elapsed}, "stage_usage": {"mortal": {}},
                "mode": "mortal", "mortal_confidence": 1.0}
    if not exact or not exact.get("candidates"):
        raise ValueError("Mortal 模式需要可靠门清 14 张手牌（副露或未核验手牌请切换其他模式）")
    feats = build_features(codes, exact, local)
    if feats is None:
        raise ValueError("Mortal 模式无法为当前手牌构造候选")
    tiles, sc, cand, cmeta, cand_idx = feats
    scores, mask = _forward(_load(), tiles, sc, cand, cmeta)
    probs = _softmax(scores)
    ranked = sorted(((cand_idx[i], float(probs[i])) for i in range(len(cand_idx))),
                    key=lambda kv: -kv[1])
    best_tile, confidence = ranked[0]
    alternatives = [{"tile": _index_to_code(t), "when": "次选",
                     "reason": "%.0f%%概率" % (p * 100)} for t, p in ranked[1:3]]
    strategy = {"stance": "Mortal蒸馏",
                "recommendation": {"action": "打牌", "tile": _index_to_code(best_tile),
                                   "reason": "Mortal级编码器（与Mortal一致率%.1f%%）" % (model_accuracy() * 100)},
                "offense": "", "defense": "",
                "alternatives": alternatives,
                "next_turn_plan": [], "call_plan": "", "placement": "",
                "next_discard": "", "uncertainties": notes,
                "confidence": "high" if confidence > 0.6 else "medium" if confidence > 0.3 else "low"}
    observed = {"hand": codes, "round": None, "self_wind": None, "remaining": None,
                "scores": {}, "dora_indicators": local.get("dora_indicators") or [],
                "dora_tiles": [], "riichi": local.get("riichi") or {}, "rivers": {}, "melds": {}}
    elapsed = round(time.perf_counter() - started, 3)
    return {"report": {"observed": observed, "strategy": strategy},
            "hand_source": hand_source, "vision_uncertainties": notes,
            "thinking_stages": {"mortal": "on"}, "elapsed_seconds": elapsed,
            "stage_seconds": {"mortal": elapsed}, "stage_usage": {"mortal": {}},
            "mode": "mortal",
            "mortal_confidence": round(confidence, 4),
            "mortal_probabilities": {_index_to_code(t): round(p, 4) for t, p in ranked},
            "mortal_candidates": [_index_to_code(t) for t in cand_idx],
            "mortal_model_accuracy": round(model_accuracy(), 4)}
