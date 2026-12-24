import sine_ssh

CMD = r'''
echo ===EVOLVE_LOG_HEAD===
head -40 /home/sine/mjtrain/evo/evolve.log
echo ===GEN07_FILES===
ls -la --time-style=+%m-%d_%H:%M /home/sine/mjtrain/evo/gen07/ | head -6
echo ===GEN07_GAME_SAMPLE===
head -c 600 /home/sine/mjtrain/evo/gen07/games.shard0.jsonl
echo
echo ===GEN18_GAME_SAMPLE===
head -c 600 /home/sine/mjtrain/evo/gen18/games.shard0.jsonl
echo
echo ===FALLBACK_GREP===
grep -o "fallback\|model_error\|conn refused\|ConnectionRefused" /home/sine/mjtrain/evo/gen18/games.shard0.jsonl | sort | uniq -c | head
grep -c "err" /home/sine/mjtrain/evo/gen18/games.shard0.jsonl
echo ===ARCH_IDS===
python3 - <<'PYEOF'
import json
rows=[json.loads(l) for l in open("/home/sine/mjtrain/evo/archive.jsonl")]
from collections import Counter
c=Counter()
for r in rows:
    rid=str(r.get("id",""))
    tag=rid.split("-")[0] if "-" in rid else rid[:6]
    c[tag]+=1
print(dict(c))
print("total",len(rows))
PYEOF
echo ===DIRECTIONS===
python3 -c "import json; d=json.load(open('/home/sine/mjtrain/evo/directions.json')); print(type(d), len(d))"
stat -c '%y %n' /home/sine/mjtrain/evo/directions.json
'''

rc, o, e = sine_ssh.run(CMD, timeout=60)
print("[exit]", rc)
print(o)
if e.strip():
    print("[stderr]", e)
