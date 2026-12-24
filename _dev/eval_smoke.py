"""冒烟评测：模型在完全未见对局（logs_smoke）上的真实一致率。

特征走生产 build_features 路径（mj-core node 求解 + read_scene 真实格式），
模型走 torch（与生产 numpy 前向已验证逐分一致）。

用法: python eval_smoke.py <model.pt>
"""
import gzip
import json
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/sine/mortal-run")
sys.path.insert(0, "/home/sine/mjtrain")

from train_encoder import Encoder
from mortal_decision import build_features
import mortal_to_npz as M

model_path = sys.argv[1] if len(sys.argv) > 1 else "/home/sine/mjtrain/encoder/model_mortal_aligned.pt"

ck = torch.load(model_path, map_location="cpu")
model = Encoder()
model.load_state_dict(ck["model"])
model.eval()
print("model", model_path, "train acc", ck.get("acc"), "unique_states", ck.get("unique_states"))

import glob
files = sorted(glob.glob("/home/sine/mortal-run/logs_smoke/*.json.gz"))
samples = []
for f in files:
    lines = [json.loads(l) for l in gzip.open(f, "rt", encoding="utf-8") if l.strip()]
    samples.extend(M.parse_game(lines))
hands = ["".join(s["hand"]) for s in samples]
inp = "\n".join(json.dumps({"hand": h}) for h in hands)
p = subprocess.run(["node", "mj_solve.js", "雀魂友人场助手.html"],
                   input=inp.encode(), capture_output=True, timeout=600)
solve = [json.loads(l) for l in p.stdout.decode().splitlines() if l.strip()]


def code(i):
    return str(i % 9 + 1) + "mps"[i // 9] if i < 27 else str(i - 26) + "z"


SEATS = {0: "own", 1: "right", 2: "across", 3: "left"}
agree = 0
total = 0
with torch.no_grad():
    for s, sv in zip(samples, solve):
        if not sv.get("ok"):
            continue
        exact = {"shanten": sv["shanten"], "win": False,
                 "discards_all": [{"tile": code(d["tile"]), "shanten": d["shanten"],
                                   "ukeire": d["ukeireTotal"]} for d in sv["discards"]]}
        local = {"hand": {"tiles": [{"name": t} for t in s["hand"]], "reliable": True,
                          "count": 14, "warnings": []},
                 "rivers": {SEATS[i]: [{"name": t} for t in s["rivers"][i]] for i in range(4)},
                 "riichi": {SEATS[i]: "candidate" for i in range(4) if s["riichi"][i]},
                 "dora_indicators": s["dora_ind"],
                 "melds": {"own": {"groups": []}},
                 "metadata": {"round": None, "self_wind": None}}
        feats = build_features(s["hand"], exact, local)
        if feats is None:
            continue
        tiles, sc, cand, cm, cidx = feats
        scores, _ = model(torch.tensor(tiles[None]), torch.tensor(sc[None]),
                          torch.tensor(cand[None]), torch.tensor(cm[None]))
        pred = cidx[int(scores.argmax(1)[0])]
        lab = M.tile_idx(s["discard"])
        total += 1
        if pred == lab:
            agree += 1
print("SMOKE unseen-game agreement: %d/%d = %.4f" % (agree, total, agree / total))
