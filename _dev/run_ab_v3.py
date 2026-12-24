"""A/B 验收第三闸：v3 vs v2 模型，档案 top4 参数，同 seed 各200局。"""
import json
import sine_ssh

# 1) 生成 ab-config-v3.json（档案 top4 参数）
PY = r'''
import json
rows=[json.loads(l) for l in open("/home/sine/mjtrain/evo/archive.jsonl")]
rows.sort(key=lambda r:r["fit"],reverse=True)
top4=[r["params"] for r in rows[:4]]
cfg={"gen":0,"profiles":{"甲":top4[0],"乙":top4[1],"丙":top4[2],"丁":top4[3]}}
json.dump(cfg,open("/home/sine/mjtrain/ab-config-v3.json","w"),ensure_ascii=False)
print("top4 fits:",[round(r["fit"],3) for r in rows[:4]])
'''
rc, o, e = sine_ssh.run("cd /home/sine/mjtrain && python3 - <<'PYEOF'\n" + PY + "\nPYEOF", timeout=30)
print("[cfg]", rc, o, e)

# 2) 启动 8184 = v3/merged，预热20次
CMD1 = r'''
cd /home/sine/mjtrain
CUDA_VISIBLE_DEVICES=0 setsid venv/bin/python -u serve_4b.py --model /home/sine/mjtrain/out-mixed-v3/merged --port 8184 > serve-8184.log 2>&1 < /dev/null &
sleep 25
for i in $(seq 1 20); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8184/v1/models)
  [ "$code" = "200" ] && break
  sleep 5
done
# 预热推理
for i in $(seq 1 20); do
  curl -s http://127.0.0.1:8184/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"mahjong-human-4b","messages":[{"role":"user","content":"A"}],"max_tokens":1,"logprobs":true}' -o /dev/null
done
curl -s -o /dev/null -w "warm_done: %{http_code} %{time_total}s\n" http://127.0.0.1:8184/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"mahjong-human-4b","messages":[{"role":"user","content":"A"}],"max_tokens":1,"logprobs":true}'
'''
rc, o, e = sine_ssh.run(CMD1, timeout=300)
print("[serve]", rc, o, e)

# 3) 启动 A/B：v3(new) 与 v2(old) 各 2 分片×100 局，同 seed
CMD2 = r'''
cd /home/sine/spbench
for s in 0 1; do
  setsid /home/sine/mjtrain/venv/bin/python -u _dev/evo_sim.py --gen 0 --rounds 100 --seed $((7000+s*500)) \
    --out /home/sine/mjtrain/ab3-v3-$s.jsonl --config /home/sine/mjtrain/ab-config-v3.json \
    --model-url http://127.0.0.1:8184/v1/chat/completions > /home/sine/mjtrain/ab3-v3-$s.log 2>&1 < /dev/null &
done
sleep 10
pgrep -cf evo_sim.py
'''
rc, o, e = sine_ssh.run(CMD2, timeout=60)
print("[ab-v3]", rc, o, e)
