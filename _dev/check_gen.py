import sine_ssh

CMD = r'''
python3 - <<'PYEOF'
import json
lines = open("/home/sine/mjtrain/evo/evolution.jsonl").read().splitlines()
for l in lines[-2:]:
    d = json.loads(l)
    print("gen", d["gen"])
    for k in ("fitness","diversity","alerts","elapsed"):
        print("  ", k, "=", d.get(k))
    print("  best:", json.dumps(d.get("best"), ensure_ascii=False)[:350])
    print("  summary:", json.dumps(d.get("summary"), ensure_ascii=False)[:700])
arch = [json.loads(l) for l in open("/home/sine/mjtrain/evo/archive.jsonl")]
print("archive entries:", len(arch))
print("sample arch keys:", sorted(arch[-1].keys()))
PYEOF
'''

rc, o, e = sine_ssh.run(CMD, timeout=120)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
