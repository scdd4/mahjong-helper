"""多策略对抗生成进化控制器 v2：档案制 Quality-Diversity（MAP-Elites-lite）。

与 v1（差分进化+精英保留）的区别：
  - 维护 archive.jsonl：所有评估过的 (参数, 适应度, 行为描述) 永久存档
  - 行为描述 2 轴：攻击性(和牌率+立直率) × 柔软度(放铳率)，3×3 生态位
  - 每代选亲本强制来自不同生态位（均匀按生态位抽样），从结构上防塌缩
  - 子代 = 精英牵引 DE + 精英邻域高斯 + 亲本扰动，sigma 按最优是否提升自适应
  - 红线告警不再回滚全局——档案里好参数天然保留，坏参数只是不入档
  - 支持多裁决服务：--model-url 逗号分隔，分片轮转分配（双卡拉满）

用法：
  python evolve.py --generations 8 --rounds-per-gen 200 --seed 1 \
      --workers 16 --work /home/sine/mjtrain/evo \
      --model-url http://127.0.0.1:8181/v1/chat/completions,http://127.0.0.1:8182/v1/chat/completions
"""
import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evo_sim import PARAM_KEYS, PARAM_RANGE, SEEDS_CONFIG, RED_LINES

NAMES = ['甲', '乙', '丙', '丁']
BINS = 3


def clamp(p):
    return {k: max(PARAM_RANGE[k][0], min(PARAM_RANGE[k][1], float(p[k])))
            for k in PARAM_KEYS}


def diversity(profiles):
    """四策略两两参数距离的最小值（L2/维度）。越小越接近塌缩。"""
    d = []
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = profiles[NAMES[i]], profiles[NAMES[j]]
            dist = math.sqrt(sum((a[k] - b[k]) ** 2 for k in PARAM_KEYS) / len(PARAM_KEYS))
            d.append(dist)
    return min(d)


def fitness(summary):
    """适应度：净点(60%)+名次(25%)+和牌质量(15%)-放铳惩罚。"""
    out = {}
    for n in NAMES:
        s = summary[n]
        net = s['net_per_hand'] / 800.0          # 归一化：±800 点 ≈ ±1
        place = (2.5 - s.get('avg_place', 2.5)) / 1.5
        quality = (s['avg_han'] - 2.0) / 4.0
        penalty = -max(0, s['dealin_rate'] - 0.15) * 3.0
        out[n] = 0.60 * net + 0.25 * place + 0.15 * quality + penalty
    return out


def check_red_lines(summary):
    """行为红线（针对单策略统计）。返回告警列表。"""
    alerts = []
    for n in NAMES:
        s = summary[n]
        if s['win_rate'] < RED_LINES['win_rate_min']:
            alerts.append('%s 和牌率过低 %.1f%%' % (n, 100 * s['win_rate']))
        if s['win_rate'] > RED_LINES['win_rate_max']:
            alerts.append('%s 和牌率过高 %.1f%%' % (n, 100 * s['win_rate']))
        if s['dealin_rate'] > RED_LINES['dealin_max']:
            alerts.append('%s 放铳率过高 %.1f%%' % (n, 100 * s['dealin_rate']))
        if s['riichi_rate'] < RED_LINES['riichi_min']:
            alerts.append('%s 立直率过低 %.1f%%' % (n, 100 * s['riichi_rate']))
        if s['riichi_rate'] > RED_LINES['riichi_max']:
            alerts.append('%s 立直率过高 %.1f%%' % (n, 100 * s['riichi_rate']))
        fr = s.get('fallback_rate')
        if fr is not None and fr > 0.30:
            alerts.append('%s 模型回退率过高 %.0f%%（服务可能不可达，结果不可信）'
                          % (n, 100 * fr))
    return alerts


# ---------- 档案（Quality-Diversity 核心） ----------

def behavior_desc(s):
    """2 轴行为描述：x=攻击性(和牌+立直)，y=柔软度(放铳)。各归一化到 [0,1]。"""
    x = min(1.0, (s['win_rate'] + s['riichi_rate']) / 0.8)
    y = min(1.0, s['dealin_rate'] / 0.30)
    return (round(x, 3), round(y, 3))


def niche_of(desc):
    return (min(BINS - 1, int(desc[0] * BINS)), min(BINS - 1, int(desc[1] * BINS)))


def load_archive(path):
    if not Path(path).exists():
        return []
    by_id = {}
    for l in open(path, encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            by_id[r['id']] = r     # 替换记录覆盖旧版
    # 按参数去重：完全相同的参数只保留 fit 最高的一条
    by_params = {}
    for r in by_id.values():
        key = tuple(round(r['params'][k], 6) for k in sorted(r['params']))
        if key not in by_params or r['fit'] > by_params[key]['fit']:
            by_params[key] = r
    return list(by_params.values())


def append_archive(path, recs):
    with open(path, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def param_dist(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in PARAM_KEYS) / len(PARAM_KEYS))


def desc_dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def cell_center(cell):
    return ((cell[0] + 0.5) / BINS, (cell[1] + 0.5) / BINS)


def select_generation(archive, rng, sigma, directions):
    """MAP-Elites + CMA-ME 轻量版选 4 个上场参数。

    - 甲=档案历史最优（精英）
    - 乙=异生态位均匀抽样（illumination，冷门行为系不灭）
    - 丙/丁=子代：变异沿"历史改进方向池"加权采样（CMA-ME 核心：
      对档案有改进的差分方向被复用），30% 概率改为朝空生态位定向
    返回 (profiles, lineage)；lineage[name]=该参数的亲本参数（用于记录改进方向）。
    """
    ranked = sorted(archive, key=lambda a: a['fit'], reverse=True)
    elite = ranked[0]
    # 第二亲本：均匀选一个与精英参数不同的档案条目（优先异生态位）
    cand = [a for a in archive if param_dist(a['params'], elite['params']) > 0.05]
    if cand:
        by_niche = {}
        for a in cand:
            by_niche.setdefault(tuple(a['niche']), []).append(a)
        key = rng.choice(list(by_niche))
        par2 = rng.choice(by_niche[key])       # 生态位内均匀抽
    else:
        par2 = elite

    # 空生态位（illumination 目标）
    filled = {tuple(a['niche']) for a in archive}
    empty = [(i, j) for i in range(BINS) for j in range(BINS) if (i, j) not in filled]

    def mutate(base, parent):
        """CMA-ME 式变异：各向同性高斯 + 历史改进方向复用。"""
        child = {k: base[k] + rng.gauss(0, sigma) for k in PARAM_KEYS}
        if directions and rng.random() < 0.6:
            d = rng.choice(directions)
            scale = rng.uniform(0.4, 1.0) * rng.choice((1, -1))
            for k in PARAM_KEYS:
                child[k] += d.get(k, 0.0) * scale
        return clamp(child), parent

    targets = []
    if empty and rng.random() < 0.5:
        # 朝空生态位：选行为描述最接近该格的档案条目作起点
        cell = rng.choice(empty)
        center = cell_center(cell)
        anchor = min(archive, key=lambda a: desc_dist(a['desc'], center))
        targets.append((anchor['params'], anchor['params']))

    e, p2 = elite['params'], par2['params']
    while len(targets) < 2:
        if rng.random() < 0.5:
            targets.append((p2, p2))   # 从异生态位亲本出发
        else:
            targets.append((e, e))     # 从精英出发

    kids = [mutate(b, p) for (b, p) in targets]
    profiles = {
        NAMES[0]: dict(e),
        NAMES[1]: dict(p2),
        NAMES[2]: kids[0][0],
        NAMES[3]: kids[1][0],
    }
    lineage = {NAMES[0]: e, NAMES[1]: p2,
               NAMES[2]: kids[0][1], NAMES[3]: kids[1][1]}
    # 去重：若子代与父本几乎相同（sigma 塌小），加大扰动打散
    seen = [profiles[NAMES[0]], profiles[NAMES[1]]]
    for n in (NAMES[2], NAMES[3]):
        tries = 0
        while any(param_dist(profiles[n], s) < 0.05 for s in seen) and tries < 5:
            profiles[n] = clamp({k: v + rng.gauss(0, 0.08)
                                 for k, v in profiles[n].items()})
            tries += 1
        seen.append(profiles[n])
    return profiles, lineage


# ---------- 对局执行 ----------

def _merge_summaries(summaries):
    """按 hands 加权合并多个分片的统计（每片座位轮转，策略参数相同）。"""
    merged = {}
    keys = ['net_per_hand', 'win_rate', 'dealin_rate', 'riichi_rate', 'avg_place']
    for n in NAMES:
        h = sum(s['summary'][n]['hands'] for s in summaries)
        wins = sum(s['summary'][n]['hands'] * s['summary'][n]['win_rate']
                   for s in summaries)
        d = {'hands': h}
        for k in keys:
            d[k] = (sum(s['summary'][n][k] * s['summary'][n]['hands']
                        for s in summaries) / h) if h else 0.0
        d['avg_han'] = (sum(s['summary'][n]['avg_han'] *
                            s['summary'][n]['hands'] * s['summary'][n]['win_rate']
                            for s in summaries) / wins) if wins else 0.0
        d['model_calls'] = sum(s['summary'][n].get('model_calls', 0) for s in summaries)
        d['fallbacks'] = sum(s['summary'][n].get('fallbacks', 0) for s in summaries)
        d['fallback_rate'] = d['fallbacks'] / max(1, d['model_calls'])
        merged[n] = d
    return merged


def run_generation(gen, args, profiles, urls):
    gen_dir = Path(args.work) / ('gen%02d' % gen)
    gen_dir.mkdir(parents=True, exist_ok=True)
    cfg = gen_dir / 'config.json'
    cfg.write_text(json.dumps({'profiles': profiles}, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    out = gen_dir / 'games.jsonl'
    workers = max(1, getattr(args, 'workers', 1))
    total_rounds = args.rounds_per_gen
    per = total_rounds // workers
    plan = [per + (1 if i < total_rounds % workers else 0) for i in range(workers)]
    plan = [x for x in plan if x > 0]
    print('[gen%d] 开赛 %d 局（%d 进程 × %d 服务: %s）...'
          % (gen, total_rounds, len(plan), len(urls), plan), flush=True)

    procs, shard_paths = [], []
    sim = str(Path(__file__).resolve().parent / 'evo_sim.py')
    for i, cnt in enumerate(plan):
        shard_out = gen_dir / ('games.shard%d.jsonl' % i)
        shard_paths.append(shard_out)
        cmd = [sys.executable, sim,
               '--gen', str(gen), '--rounds', str(cnt),
               '--seed', str(args.seed + gen * 1000 + i * 10000),
               '--out', str(shard_out), '--config', str(cfg),
               '--model-url', urls[i % len(urls)]]
        lf = open(gen_dir / ('shard%d.log' % i), 'w', encoding='utf-8')
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((p, lf, shard_out))

    deadline = time.time() + args.gen_timeout
    timed_out = False
    for p, lf, _ in procs:
        remain = max(1, deadline - time.time())
        try:
            p.wait(timeout=remain)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); timed_out = True
        lf.close()

    summaries = []
    for _, _, shard_out in procs:
        sp = Path(str(shard_out) + '.summary.json')
        if sp.exists():
            try:
                s = json.loads(sp.read_text(encoding='utf-8'))
                if s.get('rounds_done') is None and Path(str(shard_out)).exists():
                    s['rounds_done'] = sum(1 for _ in open(shard_out, encoding='utf-8'))
                summaries.append(s)
            except (ValueError, OSError):
                pass
    if not summaries:
        print('[gen%d] 所有分片均无数据，中止' % gen, flush=True)
        return None
    done = sum(s.get('rounds_done', 0) for s in summaries)
    if done < total_rounds * 0.6:
        print('[gen%d] 数据不足 %d/%d，中止' % (gen, done, total_rounds), flush=True)
        return None
    if timed_out or done < total_rounds:
        print('[gen%d] ⚠ 部分完成 %d/%d 局，用已落盘数据继续'
              % (gen, done, total_rounds), flush=True)

    # 合并 games/events（看板读取主文件）
    with open(out, 'w', encoding='utf-8') as fo, \
            open(str(out) + '.events.jsonl', 'w', encoding='utf-8') as fe:
        for sp in shard_paths:
            gp = Path(str(sp))
            if gp.exists():
                fo.write(gp.read_text(encoding='utf-8'))
                ep = Path(str(sp) + '.events.jsonl')
                if ep.exists():
                    fe.write(ep.read_text(encoding='utf-8'))
    summ = {'gen': gen, 'summary': _merge_summaries(summaries),
            'profiles': profiles, 'rounds_done': done}
    # 硬闸：模型回退率>30% 说明服务不可达、结果全是启发式回退，判整代无效
    _fb = sum(s['fallbacks'] for s in summ['summary'].values())
    _cl = sum(s['model_calls'] for s in summ['summary'].values())
    if _cl and _fb / _cl > 0.30:
        print('[gen%d] ✗ 模型回退率 %.0f%%，服务不可达，本代作废并中止'
              % (gen, 100 * _fb / _cl), flush=True)
        return None
    Path(str(out) + '.summary.json').write_text(
        json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    summary = summ['summary']
    fit = fitness(summary)
    alerts = check_red_lines(summary)
    best = max(NAMES, key=lambda n: fit[n])
    record = {'gen': gen, 'fitness': fit, 'summary': summary,
              'profiles': profiles, 'diversity': diversity(profiles),
              'best': best, 'alerts': alerts,
              'elapsed': time.strftime('%H:%M:%S')}
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generations', type=int, default=8)
    ap.add_argument('--rounds-per-gen', type=int, default=200)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--work', default='/home/sine/mjtrain/evo')
    ap.add_argument('--model-url',
                    default='http://127.0.0.1:8181/v1/chat/completions',
                    help='逗号分隔多个服务地址，分片轮转分配')
    ap.add_argument('--gen-timeout', type=int, default=3600)
    ap.add_argument('--workers', type=int, default=16,
                    help='每代并行对局进程数')
    args = ap.parse_args()
    urls = [u.strip() for u in args.model_url.split(',') if u.strip()]

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    log = work / 'evolution.jsonl'
    arc_path = work / 'archive.jsonl'
    rng = random.Random(args.seed)

    # 冷启动：档案为空则用初始四性格作为第 0 代
    archive = load_archive(arc_path)
    sigma_path = work / 'sigma.json'
    sigma = 0.12
    if sigma_path.exists():
        sigma = json.loads(sigma_path.read_text(encoding='utf-8'))['sigma']

    start_gen = len(load_lines(log)) if log.exists() else 0
    if start_gen:
        print('续跑：档案 %d 条，从 gen%d 继续' % (len(archive), start_gen), flush=True)

    # CMA-ME 方向池：对档案有改进的 (子代参数 - 亲本参数) 差分向量
    dir_path = work / 'directions.json'
    directions = []
    if dir_path.exists():
        directions = json.loads(dir_path.read_text(encoding='utf-8'))

    for gen in range(start_gen, start_gen + args.generations):
        if archive:
            profiles, lineage = select_generation(archive, rng, sigma, directions)
        else:
            profiles, lineage = {k: dict(v) for k, v in SEEDS_CONFIG.items()}, {}
        rec = run_generation(gen, args, profiles, urls)
        if rec is None:
            print('[gen%d] 中止（对局失败）' % gen, flush=True)
            break
        with open(log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print('[gen%d] 最佳=%s 适应度%.3f 多样性%.3f 告警%d 档案%d'
              % (gen, rec['best'], rec['fitness'][rec['best']],
                 rec['diversity'], len(rec['alerts']), len(archive)), flush=True)
        for a in rec['alerts']:
            print('   ⚠ ' + a, flush=True)

        # CMA-ME 方向池更新：子代若优于其亲本，记录差分方向供后续复用
        if lineage:
            by_params = {}
            for a in archive:
                by_params[tuple(round(a['params'][k], 6) for k in sorted(PARAM_KEYS))] = a['fit']
            for n in (NAMES[2], NAMES[3]):
                par = lineage.get(n)
                if par is None:
                    continue
                pkey = tuple(round(par[k], 6) for k in sorted(PARAM_KEYS))
                par_fit = by_params.get(pkey)
                if par_fit is not None and rec['fitness'][n] > par_fit + 0.02:
                    d = {k: profiles[n][k] - par[k] for k in PARAM_KEYS}
                    directions.append(d)
            directions = directions[-40:]     # 保留最近40条
            dir_path.write_text(json.dumps(directions, ensure_ascii=False),
                                encoding='utf-8')

        # 入档：红线策略不入档（坏基因自然淘汰，好基因永久保留）
        bad = {a.split()[0] for a in rec['alerts'] if a.split()[0] in NAMES}
        new_recs = []
        for n in NAMES:
            if n in bad:
                continue
            s = rec['summary'][n]
            desc = behavior_desc(s)
            new_recs.append({'id': 'g%d-%s' % (gen, n), 'gen': gen,
                             'params': rec['profiles'][n], 'fit': rec['fitness'][n],
                             'desc': desc, 'niche': niche_of(desc),
                             '_sigma': sigma})
        # 同生态位且参数近似者去重：保留更高 fit（MAP-Elites 替换规则）
        added = []
        for r in new_recs:
            dup = None
            for i, old in enumerate(archive):
                if (tuple(old['niche']) == tuple(r['niche'])
                        and param_dist(old['params'], r['params']) < 0.05):
                    dup = i
                    break
            if dup is None:
                archive.append(r)
                added.append(r)
            elif r['fit'] > archive[dup]['fit']:
                r['id'] = archive[dup]['id']   # 沿用 id，加载时后者覆盖前者
                archive[dup] = r
                added.append(r)
        append_archive(arc_path, added)

        # sigma 自适应：档案历史最优是否提升
        best_fit = max(a['fit'] for a in archive)
        prev_best = max((a['fit'] for a in archive if a['gen'] < gen),
                        default=None)
        if prev_best is not None and best_fit <= prev_best + 0.02:
            sigma = min(0.30, sigma * 1.15)     # 停滞 → 扩大探索
        else:
            sigma = max(0.04, sigma * 0.9)      # 有提升 → 收敛精修
        sigma_path.write_text(json.dumps({'sigma': sigma}), encoding='utf-8')
        print('   sigma→%.3f 档案最优%.3f 生态位%d/%d'
              % (sigma, best_fit,
                 len({tuple(a['niche']) for a in archive}), BINS * BINS), flush=True)

        (work / 'config.json').write_text(
            json.dumps({'gen': gen + 1, 'profiles': rec['profiles'],
                        'best_ever': max(archive, key=lambda a: a['fit'])['params']},
                       ensure_ascii=False, indent=1), encoding='utf-8')
    print('===== 进化完成，轨迹 %s =====' % log, flush=True)


def load_lines(path):
    return [l for l in open(path, encoding='utf-8') if l.strip()]


if __name__ == '__main__':
    main()
