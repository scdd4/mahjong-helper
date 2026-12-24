"""合并多段镜像A/B日志，按seed配对统计 challenger vs champ298。"""
import sys, os, glob, gzip, json, math
from collections import defaultdict
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

RUN = '/home/sine/mortal-run'
# (日志目录, challenger名称)
SEGS = [
    ('logs_vote_w15', 'vote'),
    ('logs_vote_w15b', 'vote'),
    ('logs_vote_w15c', 'vote'),
    ('logs_mcts3', 'mcts'),
    ('logs_mcts3b', 'mcts'),
    ('logs_mcts3c', 'mcts'),
    ('logs_conf_gap', 'conf'),
]

def parse_dir(logdir, chal):
    files = sorted(glob.glob(os.path.join(RUN, logdir, '*.json.gz')))
    group_means = []
    pts = []
    for fp in files:
        names = None
        scores = [25000] * 4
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
                    if ev.get('type') == 'start_game':
                        names = ev.get('names')
                    elif ev.get('type') in ('hora', 'ryukyoku'):
                        deltas = ev.get('deltas')
                        if deltas and len(deltas) == 4:
                            for i in range(4):
                                scores[i] += deltas[i]
        except Exception:
            continue
        if names is None:
            continue
        order = sorted(range(4), key=lambda i: -scores[i])
        ranks = [0] * 4
        for r, idx in enumerate(order):
            ranks[idx] = r + 1
        seats = [i for i, n in enumerate(names) if n == chal]
        if len(seats) != 1:
            continue
        cs = seats[0]
        pts.append(scores[cs])
        seed = os.path.basename(fp).split('_')[0]
        group_means.append((seed, ranks[cs]))
    return group_means, pts

def summarize(name, segs):
    allgm = []
    allpt = []
    for logdir, chal in segs:
        gm, pt = parse_dir(logdir, chal)
        allgm += gm
        allpt += pt
    # 按seed分组，每组4局
    byseed = defaultdict(list)
    for seed, r in allgm:
        byseed[seed].append(r)
    groups = [v for v in byseed.values() if len(v) == 4]
    n = len(groups)
    means = [sum(g) / 4 for g in groups]
    mean = sum(means) / n
    var = sum((x - mean) ** 2 for x in means) / (n - 1)
    se = math.sqrt(var / n)
    z = (mean - 2.5) / se
    ci = (mean - 1.96 * se, mean + 1.96 * se)
    sig = ci[1] < 2.5
    print('%s: games=%d groups=%d rank=%.4f SE=%.4f z=%.3f CI=[%.4f,%.4f] pt=%.1f sig=%s' % (
        name, len(allgm), n, mean, se, z, ci[0], ci[1], sum(allpt)/len(allpt), sig))

summarize('vote', [s for s in SEGS if 'vote' in s[0]])
summarize('mcts', [s for s in SEGS if 'mcts' in s[0]])
summarize('conf', [s for s in SEGS if 'conf' in s[0]])
