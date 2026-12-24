import paramiko

PY = r'''
import json, glob
for tag in ("v3","v2","human"):
    paths=glob.glob("/home/sine/mjtrain/final-%s-*.jsonl.summary.json"%tag)
    if not paths: continue
    tot={k:0.0 for k in "甲乙丙丁"}; hands=0; fb=0; calls=0
    win={k:0.0 for k in "甲乙丙丁"}; deal={k:0.0 for k in "甲乙丙丁"}
    for p in paths:
        d=json.load(open(p))["summary"]
        for k in d:
            h=d[k]["hands"]
            tot[k]+=d[k]["net_per_hand"]*h
            win[k]+=d[k]["win_rate"]*h
            deal[k]+=d[k]["dealin_rate"]*h
            fb+=d[k].get("fallbacks",0); calls+=d[k].get("model_calls",0)
        hands+=d["甲"]["hands"]
    print(tag,"games",hands,"fb%",round(fb/max(1,calls)*100,2))
    for k in "甲乙丙丁":
        print("  ",k,"net/game",round(tot[k]/hands),"win%",round(100*win[k]/hands,1),"dealin%",round(100*deal[k]/hands,1))
    print("   avg net",round(sum(tot.values())/4/hands))
'''

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)
cmd = "cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + PY + "\nPYEOF"
_, out, err = c.exec_command(cmd, timeout=60)
print(out.read().decode(errors="replace"))
e = err.read().decode(errors="replace")
if e.strip():
    print("[stderr]", e[:400])
c.close()
