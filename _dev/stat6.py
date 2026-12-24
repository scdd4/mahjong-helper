"""统计6个新实验：自动检测challenger（非champ298的名字）。"""
import os, glob, gzip, json, math
from collections import defaultdict

RUN = '/home/sine/mortal-run'
TAGS = ['rl_solo', 'rl2_solo', 'w_rl', 'w_rl2', 'w253', 'w353']

def analyze(tag):
    files = sorted(glob.glob(os.path.join(RUN, 'logs_' + tag, '*.json.gz')))
    byseed = defaultdict(list)
    chal_name = None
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
                        d = ev.get('deltas')
                        if d and len(d) == 4:
                            for i in range(4):
                                scores[i] += d[i]
        except Exception:
            continue
        if names is None:
            continue
        cands = [n for n in names if n != 'champ298']
        if len(cands) != 1:
            continue
        chal_name = cands[0]
        order = sorted(range(4), key=lambda i: -scores[i])
        ranks = [0] * 4
        for r, idx in enumerate(order):
            ranks[idx] = r + 1
        cs = names.index(chal_name)
        seed = os.path.basename(fp).split('_')[0]
        byseed[seed].append(ranks[cs])
    groups = [v for v in byseed.values() if len(v) == 4]
    if not groups:
        return None
    means = [sum(g) / 4 for g in groups]
    n = len(means)
    mean = sum(means) / n
    var = sum((x - mean) ** 2 for x in means) / (n - 1) if n > 1 else 0
    se = math.sqrt(var / n)
    z = (mean - 2.5) / se if se > 0 else 0
    ci = (mean - 1.96 * se, mean + 1.96 * se)
    return chal_name, len(files), n, mean, se, z, ci

for tag in TAGS:
    r = analyze(tag)
    if r is None:
        print('%s: NO DATA' % tag, flush=True)
        continue
    chal, games, groups, mean, se, z, ci = r
    sig = ci[1] < 2.5
    print('%s chal=%s games=%d groups=%d rank=%.4f SE=%.4f z=%.3f CI=[%.4f,%.4f] sig=%s' % (
        tag, chal, games, groups, mean, se, z, ci[0], ci[1], sig), flush=True)
