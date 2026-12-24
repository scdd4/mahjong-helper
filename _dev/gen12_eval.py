import paramiko

PY = '''
import json
lines=[json.loads(l) for l in open("/home/sine/mjtrain/evo/evolution.jsonl")]
def bestfit(d):
    f=d.get("fitness",{}); b=d.get("best")
    return f.get(b,0) if isinstance(f,dict) else f
for lo,hi,tag in ((0,6,"gen0-6 oldmodel"),(7,9,"gen7-9 v3"),(10,12,"gen10-12 v3")):
    xs=[x for x in lines if lo<=x.get("gen",0)<=hi]
    fs=[bestfit(x) for x in xs]
    print(tag,"best_each",[round(v,3) for v in fs],"avg",round(sum(fs)/len(fs),3),"div",[round(x.get("diversity",0),3) for x in xs])
arc=[json.loads(l) for l in open("/home/sine/mjtrain/evo/archive.jsonl")]
arc.sort(key=lambda r:r["fit"],reverse=True)
print("archive",len(arc),"top5",[(round(r["fit"],3),r.get("id"),r.get("gen")) for r in arc[:5]])
niche=set(tuple(r.get("niche",[])) for r in arc)
print("niche",len(niche),"/9")
for x in lines:
    if x.get("gen",0)>=7:
        s=x.get("summary",{}); b=x.get("best")
        ns={k:round(v.get("net_per_hand",0)) for k,v in s.items()}
        dr={k:round(v.get("dealin_rate",0)*100,1) for k,v in s.items()}
        print("gen",x["gen"],"best",b,"net",ns.get(b),"dealin%",dr.get(b))
'''

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)
cmd = "cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + PY + "\nPYEOF"
_, out, err = c.exec_command(cmd, timeout=60)
print(out.read().decode(errors="replace"))
e = err.read().decode(errors="replace")
if e.strip():
    print("[stderr]", e[:600])
c.close()
