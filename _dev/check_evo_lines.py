import sine_ssh

REMOTE = r'''
import json
lines=open("/home/sine/mjtrain/evo/evolution.jsonl").read().splitlines()
print("total:",len(lines))
for i,l in enumerate(lines):
    try:
        d=json.loads(l)
    except Exception as ex:
        print(i,"PARSE_ERR",str(ex)[:80]); continue
    print(i,"gen",d.get("gen"),"fit",round(d.get("fitness",0),3),"div",round(d.get("diversity",0),3),"alerts",d.get("alerts"),"elapsed",round(d.get("elapsed",0)/60,1),"min")
PYEOF_MARKER
'''

CMD = "cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + REMOTE.replace("PYEOF_MARKER","") + "\nPYEOF\necho ===FILES===\nls -la --time-style=+%m-%d_%H:%M /home/sine/mjtrain/evo/evolution.jsonl /home/sine/mjtrain/evo/archive.jsonl\nwc -l /home/sine/mjtrain/evo/archive.jsonl\necho ===LOGTAIL===\ntail -25 /home/sine/mjtrain/evo/evolve.log"

rc, o, e = sine_ssh.run(CMD, timeout=60)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
