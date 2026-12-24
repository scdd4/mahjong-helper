import sine_ssh

CMD = r'''
python3 - <<'PYEOF'
import json, glob, os, itertools
games = []
for path in sorted(glob.glob("/home/sine/mjtrain/evo/gen*/games.shard*.jsonl")):
    if path.endswith(".events.jsonl") or path.endswith(".summary.json"):
        continue
    gen = os.path.basename(os.path.dirname(path))
    cur = None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        try: d = json.loads(line)
        except Exception: continue
        if "res" not in d: continue
        if d.get("round", 0) == 0:
            cur = {"gen": gen, "rows": []}
        if cur is not None:
            cur["rows"].append(d)
            if d["round"] >= 7 and "carry_sticks" not in d.get("res", {}):
                games.append(cur); cur = None
    if cur is not None and len(cur["rows"]) >= 2 and cur["rows"][-1]["round"] >= 7:
        games.append(cur)

agg = {}
for g in games:
    rows = g["rows"]
    for s in range(4):
        name = rows[0]["seats"][s]
        net = rows[-1]["res"]["scores"][s] - 25000
        agg.setdefault(g["gen"], {}).setdefault(name, []).append(net)

old = {}
for line in open("/home/sine/mjtrain/evo/evolution.jsonl", encoding="utf-8"):
    d = json.loads(line)
    old["gen%02d" % d["gen"]] = d["fitness"]

print("gen | 真实净点/半庄 (n局) | 旧适应度")
agree = tot = 0
for gen in sorted(agg):
    gf = {k: sum(v)/len(v) for k, v in agg[gen].items()}
    n = {k: len(v) for k, v in agg[gen].items()}
    of = old.get(gen, {})
    print(gen, "|", " | ".join(f"{k} {gf[k]:+7.0f}(n={n[k]}) old {of.get(k, float('nan')):+.3f}" for k in ["甲","乙","丙","丁"] if k in gf))
    ks = [k for k in ["甲","乙","丙","丁"] if k in gf and k in of]
    for a, b in itertools.combinations(ks, 2):
        tot += 1; agree += (gf[a] > gf[b]) == (of[a] > of[b])
print(f"\ntrue-net vs old-fitness pairwise agreement: {agree}/{tot} = {agree/max(tot,1):.1%}")
PYEOF
'''

rc, o, e = sine_ssh.run(CMD, timeout=180)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
