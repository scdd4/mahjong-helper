import sine_ssh

CMD = r'''
python3 - <<'PYEOF'
import json, glob
for p in glob.glob("/home/sine/mjtrain/evo/gen06/games.shard*.jsonl")[:2]:
    lines = open(p).read().splitlines()
    bad = 0
    for i, l in enumerate(lines):
        try:
            d = json.loads(l)
        except Exception as ex:
            print(p, "line", i, "PARSE FAIL", l[:120]); bad += 1; continue
        if "res" not in d:
            print(p, "line", i, "no res, keys:", list(d.keys()), str(d)[:150]); bad += 1
    print(p, "lines:", len(lines), "bad:", bad)
PYEOF
'''

rc, o, e = sine_ssh.run(CMD, timeout=120)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
