"""路径B：从日志挖掘 Mortal 在对手立直时的放铳倾向。
统计对手立直后 Mortal 弃牌中"现物/筋/两筋安全牌"占比，
量化防守覆盖层的可介入空间。
"""
import gzip, glob, json, random, os
from collections import Counter

files = sorted(glob.glob('/home/sine/mortal-run/logs_all/*.json.gz'))
random.Random(42).shuffle(files)
files = files[:3000]   # 3000 局抽样，足够统计

stats = Counter()
examples = []

for fp in files:
    try:
        with gzip.open(fp, 'rt', encoding='utf-8') as f:
            events = [json.loads(l) for l in f if l.strip()]
    except Exception:
        continue
    rivers = {i: [] for i in range(4)}
    riichi = set()
    for ev in events:
        t = ev.get('type')
        if t == 'dahai':
            a = ev['actor']
            rivers[a].append(ev['pai'])
            if ev.get('meta', {}).get('riichi'):
                riichi.add(a)
        elif t == 'reach' and ev.get('actor') is not None:
            riichi.add(ev['actor'])
    if not riichi:
        continue
    # 统计立直发生后的 mortal(actor 0) 弃牌
    seen_reach = False
    for ev in events:
        if ev.get('type') == 'reach':
            seen_reach = True
        if ev.get('type') == 'dahai' and seen_reach and ev['actor'] == 0:
            pai = ev['pai']
            stats['discards_after_riichi'] += 1
            # 现物：任一立直家牌河里有这张
            genbutsu = any(pai in rivers[r] for r in riichi if r != 0)
            if genbutsu:
                stats['genbutsu'] += 1
            # 筋：数牌且对应筋牌在立直家牌河
            suji = False
            if not pai.endswith('z') and pai[0].isdigit():
                n = int(pai[0])
                suji_tiles = {4: (1, 7), 5: (2, 8), 6: (3, 9)}.get(n, ())
                for r in riichi:
                    if r == 0:
                        continue
                    for s in suji_tiles:
                        if str(s) + pai[1] in rivers[r]:
                            suji = True
            if suji:
                stats['suji'] += 1
            if not genbutsu and not suji:
                stats['unsafe'] += 1

n = stats['discards_after_riichi']
print('games sampled', len(files))
print('discards after opponent riichi', n)
if n:
    print('genbutsu rate %.4f' % (stats['genbutsu'] / n))
    print('suji rate %.4f' % (stats['suji'] / n))
    print('neither (unsafe) rate %.4f' % (stats['unsafe'] / n))
print('DEFENSE_DONE')
