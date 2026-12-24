import sine_ssh

PY = r'''
import json
for g in (6,7,8,12,18):
    s=json.load(open("/home/sine/mjtrain/evo/gen%02d/games.jsonl.summary.json"%g))
    m=s["summary"]["甲"]
    print("gen",g,"keys:",sorted(m.keys()))
    print("   hands",m["hands"],"model_calls",m.get("model_calls"),"fallbacks",m.get("fallbacks"))
'''

CMD = (
    "cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + PY + "\nPYEOF\n"
    "echo ===SERVE_LOG===\n"
    "ls -la --time-style=+%m-%d_%H:%M /home/sine/mjtrain/serve-8184.log 2>/dev/null && tail -8 /home/sine/mjtrain/serve-8184.log\n"
    "echo ===SHARD0_LOG_1419===\n"
    "head -8 /home/sine/mjtrain/evo/gen07/shard0.log 2>/dev/null\n"
    "echo ===PS_ALL===\n"
    "pgrep -af 'python' | grep -vE 'pgrep|train_human' | head\n"
)

rc, o, e = sine_ssh.run(CMD, timeout=60)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
