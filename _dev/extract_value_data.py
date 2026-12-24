"""从对局日志提取 obs + 最终顺位标签，用于训练结果监督价值网络。

新范式核心：现有 Mortal 是纯 DQN（时序差分学习，只用单步奖励）。
本方案用对局最终结果（顺位）作监督信号，训练价值网络 V(obs)→预测最终顺位，
再用它做学习式前瞻搜索，替代此前 MCTS 的弱手工信号（向听/进张）。

用法: python extract_value_data.py <logdir> <out.npz> [max_games]
"""
import gzip, json, sys, os, glob, numpy as np
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
from libriichi.state import PlayerState

LOGDIR = sys.argv[1]
OUT = sys.argv[2]
MAX_GAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 3000

files = sorted(glob.glob(os.path.join(LOGDIR, "*.json.gz")))[:MAX_GAMES]
obs_list, label_list = [], []

for gi, fp in enumerate(files):
    players = [PlayerState(i) for i in range(4)]
    scores = [25000] * 4
    samples = []
    try:
        with gzip.open(fp, 'rt', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                et = ev.get('type')
                s = json.dumps(ev, ensure_ascii=False)
                for p in players:
                    try:
                        p.update(s)
                    except Exception:
                        pass
                if et == 'tsumo':
                    actor = ev.get('actor')
                    try:
                        obs, mask = players[actor].encode_obs(4, False)
                        samples.append((actor, obs))
                    except Exception:
                        pass
                elif et in ('hora', 'ryukyoku'):
                    d = ev.get('deltas')
                    if d and len(d) == 4:
                        for i in range(4):
                            scores[i] += d[i]
    except Exception:
        continue
    order = sorted(range(4), key=lambda i: -scores[i])
    ranks = [0] * 4
    for r, idx in enumerate(order):
        ranks[idx] = r + 1
    for pid, obs in samples:
        obs_list.append(obs)
        label_list.append(ranks[pid])
    if (gi + 1) % 500 == 0:
        print('extracted %d games, %d samples' % (gi + 1, len(obs_list)), flush=True)

X = np.array(obs_list, dtype=np.uint8)
y = np.array(label_list, dtype=np.float32)
np.savez(OUT, X=X, y=y)
print('SAVED %s X=%s y=%s' % (OUT, str(X.shape), str(y.shape)), flush=True)
