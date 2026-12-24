"""统计 PPO2 A/B：配对 rank，challenger=chal_ppo2 vs champion=ensemble(w37)。"""
import glob, gzip, json, math
from collections import defaultdict

files = sorted(glob.glob('/home/sine/mortal-run/logs_ppo2ab/*.json.gz'))
byseed = defaultdict(list)
for fp in files:
    names = None
    scores = [25000] * 4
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
    if names is None or 'chal_ppo2' not in names:
        continue
    cs = names.index('chal_ppo2')
    order = sorted(range(4), key=lambda i: -scores[i])
    ranks = [0] * 4
    for r, idx in enumerate(order):
        ranks[idx] = r + 1
    seed = fp.split('/')[-1].split('_')[0]
    byseed[seed].append(ranks[cs])

groups = [v for v in byseed.values() if len(v) == 4]
means = [sum(g) / 4 for g in groups]
n = len(means)
mean = sum(means) / n
var = sum((x - mean) ** 2 for x in means) / (n - 1) if n > 1 else 0
se = math.sqrt(var / n)
z = (mean - 2.5) / se if se > 0 else 0
ci = (mean - 1.96 * se, mean + 1.96 * se)
print('files=%d seeds=%d groups=%d' % (len(files), len(byseed), n))
print('rank=%.4f SE=%.4f z=%.3f CI=[%.4f,%.4f]' % (mean, se, z, ci[0], ci[1]))
print('sig_exclude_2.5=%s' % (ci[1] < 2.5))
