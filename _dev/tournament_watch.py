"""等待当前模型对战完成→切下一个模型→继续，最后汇总三方结果。"""
import paramiko
import time

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)


def exec_cmd(cmd, timeout=60):
    _, out, err = c.exec_command(cmd, timeout=timeout)
    return out.read().decode(errors="replace"), err.read().decode(errors="replace")


def wait_done(model, timeout_s=28800):
    """等 16 个 .done 文件"""
    start = time.time()
    while time.time() - start < timeout_s:
        o, _ = exec_cmd("ls /home/sine/mjtrain/final-%s-*.jsonl.done 2>/dev/null | wc -l" % model)
        n = int(o.strip() or 0)
        if n >= 16:
            print("%s DONE at %s" % (model, time.strftime("%H:%M")), flush=True)
            return True
        time.sleep(60)
    print("%s TIMEOUT (%d/16 done)" % (model, n), flush=True)
    return False


def switch_model(path, label):
    """kill 当前 serve，启动新模型，预热"""
    o, _ = exec_cmd("pgrep -f 'serve_4b.py --port 8184' | head -1")
    pid = o.strip()
    if pid:
        exec_cmd("kill %s; sleep 3" % pid)
    cmd = ("cd /home/sine/mjtrain && CUDA_VISIBLE_DEVICES=0 setsid venv/bin/python -u serve_4b.py "
           "--model %s --port 8184 > serve-8184.log 2>&1 < /dev/null & " % path)
    exec_cmd(cmd)
    time.sleep(25)
    # 预热
    warm = ("for i in $(seq 1 20); do curl -s http://127.0.0.1:8184/v1/chat/completions "
            "-H 'Content-Type: application/json' -d '{\"model\":\"mahjong-human-4b\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"A\"}],\"max_tokens\":1,"
            "\"logprobs\":true}' -o /dev/null; done; "
            "curl -s -o /dev/null -w '%%{http_code} %%{time_total}s\\n' http://127.0.0.1:8184/v1/models")
    o, _ = exec_cmd(warm, timeout=180)
    print("[serve %s] %s" % (label, o.strip()), flush=True)


# 1) 等 v3 完成
ok = wait_done("v3")
if not ok:
    c.close()
    raise SystemExit(1)

# 2) 切 v2，启动
switch_model("/home/sine/mjtrain/out-mixed-v2/merged", "v2")
o, _ = exec_cmd("bash /home/sine/mjtrain/tournament.sh v2 1000 30000")
print("[launch v2]", o.strip(), flush=True)

# 3) 等 v2 完成
ok = wait_done("v2")
if not ok:
    c.close()
    raise SystemExit(1)

# 4) 切 initial，启动
switch_model("/home/sine/mjtrain/out-human-4b/merged", "human")
o, _ = exec_cmd("bash /home/sine/mjtrain/tournament.sh human 1000 40000")
print("[launch human]", o.strip(), flush=True)

# 5) 等 human 完成
ok = wait_done("human")
if not ok:
    c.close()
    raise SystemExit(1)

# 6) 汇总三方
summary_py = r'''
import json, glob
for tag in ("v3","v2","human"):
    tot={k:0.0 for k in "甲乙丙丁"}; hands=0
    for p in glob.glob("/home/sine/mjtrain/final-%s-*.jsonl.summary.json"%tag):
        d=json.load(open(p))["summary"]
        for k in d:
            tot[k]+=d[k]["net_per_hand"]*d[k]["hands"]
        hands+=d["甲"]["hands"]
    print(tag,"games",hands,"net/game",{k:round(v/hands) for k,v in tot.items()},
          "avg",round(sum(tot.values())/4/hands))
'''
o, e = exec_cmd("cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + summary_py + "\nPYEOF")
print("=== FINAL 3-WAY ===", flush=True)
print(o, flush=True)
if e.strip():
    print("[stderr]", e[:400], flush=True)
c.close()
