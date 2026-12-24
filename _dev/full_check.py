import sine_ssh

# 服务器端 python 汇总脚本（避免 heredoc 引号问题，单独变量）
PY = r'''
import json, os, glob, re
M="/home/sine/mjtrain"
E=M+"/evo"

print("=== [1] 训练完整性 ===")
log=open(M+"/train-v3.log",errors="replace").read().replace("\r","\n")
lines=log.splitlines()
print("日志行数:",len(lines))
# 配置
for l in lines[:40]:
    if any(k in l.lower() for k in ("model","data","steps","rank","max_steps","learning_rate","seq")):
        print("  CFG:",l.strip()[:140])
# loss 采样
losses=re.findall(r"'loss': '([0-9.]+)'",log)
grads=re.findall(r"'grad_norm': '([0-9.]+)'",log)
print("loss记录数:",len(losses),"grad记录数:",len(grads))
if losses:
    f=[float(x) for x in losses]
    print("loss首/中/末:",f[0],f[len(f)//2],f[-1],"最小",min(f),"最大",max(f))
    # 回升检测：后1/3是否明显高于前段
    print("nan/inf:",any(x!=x or x>1e6 for x in f))
print("结尾:",[l.strip()[:100] for l in lines[-4:]])
# 产物
for d in ("checkpoint-500","checkpoint-1000","checkpoint-1500","checkpoint-2000","final","merged"):
    p=M+"/out-mixed-v3/"+d
    if os.path.isdir(p):
        fs=glob.glob(p+"/*")
        sz=sum(os.path.getsize(x) for x in fs if os.path.isfile(x))/1e6
        print("  产物",d,"文件数",len(fs),"大小%.0fMB"%sz)
    else: print("  产物",d,"MISSING")

print("=== [2] 数据完整性 ===")
for f in ("human-train.jsonl","mixed-v3.jsonl","mixed-v2.jsonl"):
    p=M+"/data/"+f
    if os.path.exists(p):
        n=sum(1 for _ in open(p,errors="replace"))
        print("  ",f,n,"行")
sp=glob.glob(M+"/sp3/distill.s*.jsonl")
nsp=sum(sum(1 for _ in open(x,errors="replace")) for x in sp)
print("   sp3分片数",len(sp),"总样本",nsp)
# mixed-v3 去重检查
seen=set(); dup=0; n=0
for l in open(M+"/data/mixed-v3.jsonl",errors="replace"):
    n+=1
    try:
        d=json.loads(l)
        key=d.get("prompt") or l.strip()
        if key in seen: dup+=1
        seen.add(key)
    except: pass
print("   mixed-v3 行数",n,"重复prompt",dup)

print("=== [3] 验收三闸 ===")
p=M+"/eval-v3-bench.json"
if os.path.exists(p):
    d=json.load(open(p))
    print("  闸1 人类基准:",{k:d[k] for k in d if k in ("acc","total","correct","human_riichi","human_early")} or str(d)[:200])
# 读日志汇总
ev=open(M+"/eval-v3.log",errors="replace").read()
mm=re.findall(r"总: (\d+)/(\d+) = ([\d.]+)%",ev)
print("  闸1 日志汇总:",mm[-1] if mm else "none")
ck=open(M+"/eval-v3-ckpt.log",errors="replace").read()
print("  闸2 ckpt FINAL:",re.findall(r"FINAL acc=([\d.]+)",ck))

print("=== [4] A/B 第三闸进度 ===")
for tag in ("v3","v2"):
    for s in (0,1):
        done=M+"/ab3-%s-%d.jsonl.done"%(tag,s)
        sp=M+"/ab3-%s-%d.jsonl.summary.json"%(tag,s)
        if os.path.exists(sp):
            d=json.load(open(sp)); m=d["summary"]
            net={k:round(m[k]["net_per_hand"]) for k in m}
            fb={k:round(m[k].get("fallback_rate",0)*100,1) for k in m}
            print("  ab3-%s-%d done=%s net=%s fallback%%=%s"%(tag,s,os.path.exists(done),net,fb))
        else:
            j=M+"/ab3-%s-%d.jsonl"%(tag,s)
            cnt=sum(1 for _ in open(j,errors="replace")) if os.path.exists(j) else 0
            print("  ab3-%s-%d 未出summary, 已落盘%d局"%(tag,s,cnt))

print("=== [5] 进化状态（回滚后）===")
el=open(E+"/evolution.jsonl",errors="replace").read().splitlines()
print("  evolution行数",len(el),"最后gen",json.loads(el[-1]).get("gen") if el else "-")
arc=[json.loads(l) for l in open(E+"/archive.jsonl",errors="replace")]
print("  档案条数",len(arc),"最优fit",round(max(a["fit"] for a in arc),3))
print("  方向池",len(json.load(open(E+"/directions.json"))))
print("  备份文件:",[x for x in os.listdir(E) if ".bad-" in x])
print("  bad目录数:",len([x for x in os.listdir(E) if x.startswith("bad-gen")]))
'''

CMD = ("cd /home/sine/mjtrain && date && python3 - <<'PYEOF'\n" + PY + "\nPYEOF\n"
       "echo '=== [6] 进程/GPU ==='\n"
       "pgrep -af 'train_human_policy|evolve.py|evo_sim.py|eval_|serve_4b' | grep -v pgrep | head -12 || echo NO_PROC\n"
       "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader\n"
       "echo '=== [7] serve8184 ==='\n"
       "curl -s -o /dev/null -w '%{http_code} %{time_total}s\\n' http://127.0.0.1:8184/v1/models --max-time 5")

rc, o, e = sine_ssh.run(CMD, timeout=180)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e[:1500])
