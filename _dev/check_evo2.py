import sine_ssh

PY = r'''
import json
rows=[json.loads(l) for l in open("/home/sine/mjtrain/evo/archive.jsonl")]
rows.sort(key=lambda r: r.get("fitness",0), reverse=True)
for r in rows[:6]:
    print(round(r.get("fitness",0),3), r.get("id", r.get("name")), r.get("niche"))
print("archive:", len(rows))
# timeline of gen lines
lines=open("/home/sine/mjtrain/evo/evolution.jsonl").read().splitlines()
for i,l in enumerate(lines):
    d=json.loads(l)
    f=d.get("fitness")
    if isinstance(f,dict): f=f.get("best",f)
    print(i, "gen", d.get("gen"), "fit", f, "div", d.get("diversity"), "alerts", d.get("alerts"))
'''

CMD = (
    "ls -la --time-style=+%m-%d_%H:%M /home/sine/mjtrain/evo/ | grep -E 'gen|jsonl' | head -30\n"
    "echo ===PY===\n"
    "cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + PY + "\nPYEOF\n"
    "echo ===TRAIN_START===\n"
    "head -c 300 /home/sine/mjtrain/train-v3.log | tr '\\r' '\\n' | head -3\n"
    "stat -c '%y' /home/sine/mjtrain/train-v3.log\n"
    "echo ===SERVE===\n"
    "pgrep -af serve_4b | grep -v pgrep || echo NO_SERVE\n"
    "ls -la --time-style=+%m-%d_%H:%M /home/sine/mjtrain/evo/evolve.log\n"
)

rc, o, e = sine_ssh.run(CMD, timeout=60)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
