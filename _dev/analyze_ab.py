"""分析镜像 A/B 评测结果：按 seed 配对统计 challenger vs champion。
用法: python analyze_ab.py <logdir> <challenger_name> <champion_name>
"""
import sys, os, glob, gzip, json, math
sys.path.insert(0, "/home/sine/mortal-stage/Mortal-main")

LOGDIR = sys.argv[1]
CHAL = sys.argv[2]
CHAMP = sys.argv[3]

# 解析每个 json.gz 的 end_game，提取四家最终名次与点数
# 日志格式: start_game names=[...] seed=[...]; end_game scores=[...]
files = sorted(glob.glob(os.path.join(LOGDIR, "*.json.gz")))
print("log files:", len(files))

records = []
for fp in files:
    names = None
    scores = [25000, 25000, 25000, 25000]
    try:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "start_game":
                    names = ev.get("names")
                elif ev.get("type") in ("hora", "ryukyoku"):
                    deltas = ev.get("deltas")
                    if deltas and len(deltas) == 4:
                        for i in range(4):
                            scores[i] += deltas[i]
    except Exception as e:
        continue
    if names is None:
        continue
    # 名次：分数降序，同分按座位顺序（简化，麻将同分罕见）
    order = sorted(range(4), key=lambda i: -scores[i])
    ranks = [0]*4
    for r, idx in enumerate(order):
        ranks[idx] = r + 1
    chal_seats = [i for i, n in enumerate(names) if n == CHAL]
    if len(chal_seats) != 1:
        continue
    cs = chal_seats[0]
    records.append({
        "file": os.path.basename(fp),
        "chal_rank": ranks[cs],
        "chal_pt": scores[cs],
        "chal_seat": cs,
    })

print("parsed games:", len(records))
if not records:
    sys.exit(1)

# 按 seed 分组（文件名 seed_12345_x.json.gz），每组 4 局 challenger 轮换座位
from collections import defaultdict
groups = defaultdict(list)
for r in records:
    seed = r["file"].split("_")[0]
    groups[seed].append(r)

# 每组的 challenger 平均名次（4 局镜像平均，理论基准 2.5）
group_means = []
for seed, rs in groups.items():
    if len(rs) == 4:
        group_means.append(sum(x["chal_rank"] for x in rs)/4)

n = len(group_means)
if n == 0:
    print("no complete 4-game groups")
    sys.exit(1)

mean = sum(group_means)/n
var = sum((x-mean)**2 for x in group_means)/(n-1)
se = math.sqrt(var/n)
# 1v3 对称基准：challenger 期望名次 2.5
diff = mean - 2.5
z = diff/se if se > 0 else 0
# 95% CI
ci_lo = mean - 1.96*se
ci_hi = mean + 1.96*se

print("=== 配对统计（按 seed 分组，每组 4 局镜像）===")
print("complete groups:", n)
print("challenger avg rank: %.4f" % mean)
print("baseline (1v3 symmetric): 2.5000")
print("difference: %.4f" % diff)
print("SE: %.4f" % se)
print("z: %.3f" % z)
print("95%% CI: [%.4f, %.4f]" % (ci_lo, ci_hi))
print("significant (p<0.05, two-sided):", abs(z) > 1.96)
print("challenger STRONGER (rank<2.5, CI excludes 2.5):", ci_hi < 2.5)
print("challenger WEAKER (rank>2.5, CI excludes 2.5):", ci_lo > 2.5)

# 平均点数
pts = [r["chal_pt"] for r in records]
print("challenger avg pt: %.2f" % (sum(pts)/len(pts)))
