"""扫描所有评测日志目录，自动检测challenger，计算配对rank。"""
import os, glob, gzip, json, math
from collections import defaultdict

RUN = '/home/sine/mortal-run'
dirs = sorted(glob.glob(os.path.join(RUN, 'logs_*')))

def analyze(logdir):
    files = sorted(glob.glob(os.path.join(logdir, '*.json.gz')))
    if len(files) < 100:
        return None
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
                        deltas = ev.get('deltas')
                        if deltas and len(deltas) == 4:
                            for i in range(4):
                                scores[i] += deltas[i]
        except Exception:
            continue
        if names is None:
            continue
        # challenger = 非champ298的那个名字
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
    return chal_name, len(files), n, mean, se, z

rows = []
for d in dirs:
    r = analyze(d)
    if r:
        rows.append((os.path.basename(d),) + r)

rows.sort(key=lambda x: x[4])
print('%-18s %-10s %6s %5s %8s %7s %7s' % ('dir','chal','games','groups','rank','SE','z'))
for name, chal, games, groups, mean, se, z in rows:
    print('%-18s %-10s %6d %5d %8.4f %7.4f %7.3f' % (name, chal, games, groups, mean, se, z))
