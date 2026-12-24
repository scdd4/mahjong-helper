"""验证：从对局日志重放提取 Mortal obs 的可行性（新范式的数据基础）。"""
import gzip, json, sys
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
from libriichi.state import PlayerState

logfile = sys.argv[1]
players = [PlayerState(i) for i in range(4)]
count = 0
errs = 0
with gzip.open(logfile, 'rt', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        s = json.dumps(ev, ensure_ascii=False)
        for p in players:
            try:
                p.update(s)
            except Exception:
                errs += 1
        if ev.get('type') == 'tsumo':
            actor = ev.get('actor')
            try:
                obs, mask = players[actor].encode_obs(4, False)
                print('OBS_OK shape=%s mask=%s shanten=%s' % (
                    str(obs.shape), str(mask.shape), players[actor].shanten), flush=True)
                count += 1
                if count >= 3:
                    break
            except Exception as e:
                print('ENCODE_ERR', repr(e)[:200], flush=True)
print('DONE count=%d update_errs=%d' % (count, errs), flush=True)
