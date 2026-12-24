"""终局 1v3 镜像对战：对指定模型跑 1000 局（16进程×~63局），档案top4固定座位。"""
import sys
import paramiko

MODEL = sys.argv[1] if len(sys.argv) > 1 else "v3"   # v3 / v2 / human
TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
SEED_BASE = {"v3": 20000, "v2": 30000, "human": 40000}[MODEL]

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)

# 清理旧产物
cmd = "rm -f /home/sine/mjtrain/final-%s-*.jsonl* /home/sine/mjtrain/final-%s-*.log" % (MODEL, MODEL)
c.exec_command(cmd, timeout=20)

# 16 进程，均分局数
per = TOTAL // 16
rem = TOTAL % 16
cmd = "cd /home/sine/spbench && "
for i in range(16):
    rounds = per + (1 if i < rem else 0)
    seed = SEED_BASE + i * 100
    cmd += ("setsid /home/sine/mjtrain/venv/bin/python -u _dev/evo_sim.py --gen 0 --rounds %d "
            "--seed %d --out /home/sine/mjtrain/final-%s-%d.jsonl "
            "--config /home/sine/mjtrain/final-config.json "
            "--model-url http://127.0.0.1:8184/v1/chat/completions "
            "> /home/sine/mjtrain/final-%s-%d.log 2>&1 < /dev/null & " % (rounds, seed, MODEL, i, MODEL, i))
cmd += "sleep 8; pgrep -cf evo_sim.py"
_, out, err = c.exec_command(cmd, timeout=60)
print("[launch]", out.read().decode(errors="replace").strip())
e = err.read().decode(errors="replace")
if e.strip():
    print("[stderr]", e[:300])
c.close()
