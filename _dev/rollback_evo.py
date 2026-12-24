import sine_ssh

PY = r'''
import json, shutil, os, time
W="/home/sine/mjtrain/evo"
ts=time.strftime("%H%M")
# 1) 备份污染版
for f in ("evolution.jsonl","archive.jsonl","directions.json"):
    shutil.copy(W+"/"+f, W+"/"+f+".bad-"+ts)
# 2) evolution.jsonl 只保留前7行(gen0-6)
lines=open(W+"/evolution.jsonl").read().splitlines()
assert len(lines)==19, len(lines)
open(W+"/evolution.jsonl","w").write("\n".join(lines[:7])+"\n")
print("evolution.jsonl -> 7 lines")
# 3) archive 只保留 seed/g0..g6 的条目
rows=[json.loads(l) for l in open(W+"/archive.jsonl")]
bad_tags={"g7","g8","g9","g10","g11","g12","g13","g14","g15","g16","g17","g18"}
keep=[r for r in rows if str(r.get("id","")).split("-")[0] not in bad_tags]
with open(W+"/archive.jsonl","w") as f:
    for r in keep: f.write(json.dumps(r,ensure_ascii=False)+"\n")
print("archive:",len(rows),"->",len(keep))
# 4) 方向池清空（污染差分不可分辨，宁缺毋滥）
json.dump([], open(W+"/directions.json","w"))
print("directions reset to []")
# 5) 删除污染代目录 gen07-gen18（已备份主文件，目录可删）
import subprocess
for g in range(7,19):
    d=W+"/gen%02d"%g
    if os.path.isdir(d): shutil.move(d, W+"/bad-gen%02d"%g)
print("gen07-18 dirs moved to bad-gen*")
'''

CMD = "cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + PY + "\nPYEOF\necho ===VERIFY===\nwc -l /home/sine/mjtrain/evo/evolution.jsonl /home/sine/mjtrain/evo/archive.jsonl\nls /home/sine/mjtrain/evo/ | head -30"

rc, o, e = sine_ssh.run(CMD, timeout=120)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
