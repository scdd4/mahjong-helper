"""多进程提取价值网络数据：只取 challenger 座位决策点，每局限量采样。"""
import gzip, json, sys, os, glob, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")
from libriichi.state import PlayerState

LOGDIR = sys.argv[1]
OUT = sys.argv[2]
MAX_GAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 500
MAX_PER_GAME = 20
NPROC = 8
CHAL = 'ensemble'

files = sorted(glob.glob(os.path.join(LOGDIR, "*.json.gz")))[:MAX_GAMES]

def process(fp):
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
                    # 只提取 challenger 座位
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
        return []
    order = sorted(range(4), key=lambda i: -scores[i])
    ranks = [0] * 4
    for r, idx in enumerate(order):
        ranks[idx] = r + 1
    # 均匀采样每局最多 MAX_PER_GAME 个决策点
    if len(samples) > MAX_PER_GAME:
        idxs = np.linspace(0, len(samples) - 1, MAX_PER_GAME).astype(int)
        samples = [samples[i] for i in idxs]
    return [(obs, ranks[pid]) for pid, obs in samples]

if __name__ == '__main__':
    print('files=%d nproc=%d max_per_game=%d' % (len(files), NPROC, MAX_PER_GAME), flush=True)
    with Pool(NPROC) as pool:
        results = pool.map(process, files, chunksize=5)
    obs_list, label_list = [], []
    for rs in results:
        for obs, rank in rs:
            obs_list.append(obs)
            label_list.append(rank)
    X = np.array(obs_list, dtype=np.uint8)
    y = np.array(label_list, dtype=np.float32)
    np.savez(OUT, X=X, y=y)
    print('SAVED %s X=%s y=%s' % (OUT, str(X.shape), str(y.shape)), flush=True)
