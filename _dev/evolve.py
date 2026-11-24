"""多策略对抗生成进化控制器：循环赛 → 适应度 → 差分进化 → 监督纠偏。

每代：
  1. evo_sim.py 跑 round-robin 循环赛（甲乙丙丁座位轮转）
  2. 计算适应度（净点 60% + 名次 25% + 和牌质量 15% - 放铳惩罚）
  3. 差分进化：精英保留 + 交叉 + 高斯变异（sigma 逐代衰减）
  4. 监督：参数 clamp / 行为红线 / 多样性塌缩 / 适应度回退 / 极端动作
     → 超阈值自动回滚到上代 + 告警
  5. 写入 config.json 供下一代使用，追加 evolution.jsonl 轨迹

用法：
  python evolve.py --generations 8 --rounds-per-gen 200 --seed 1 \
      --work /home/sine/mjtrain/evo --model-url http://127.0.0.1:8181/v1/chat/completions
"""
import argparse
import copy
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evo_sim import PARAM_KEYS, PARAM_RANGE, SEEDS_CONFIG, RED_LINES

NAMES = ['甲', '乙', '丙', '丁']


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


def check_red_lines(summary, profiles):
    """监督：返回告警列表（空 = 正常）。"""
    alerts = []
    for n in NAMES:
        s = summary[n]
        if s['win_rate'] < RED_LINES['win_rate_min']:
            alerts.append('%s 和牌率过低 %.1f%%（钻牛角尖：只防守不和牌）'
                          % (n, 100 * s['win_rate']))
        if s['win_rate'] > RED_LINES['win_rate_max']:
            alerts.append('%s 和牌率过高 %.1f%%（可能极端速攻）'
                          % (n, 100 * s['win_rate']))
        if s['dealin_rate'] > RED_LINES['dealin_max']:
            alerts.append('%s 放铳率过高 %.1f%%（极端冒进）'
                          % (n, 100 * s['dealin_rate']))
        if s['riichi_rate'] < RED_LINES['riichi_min']:
            alerts.append('%s 立直率过低 %.1f%%（默听极端化）'
                          % (n, 100 * s['riichi_rate']))
        if s['riichi_rate'] > RED_LINES['riichi_max']:
            alerts.append('%s 立直率过高 %.1f%%（无脑立直）'
                          % (n, 100 * s['riichi_rate']))
    dv = diversity(profiles)
    if dv < 0.10:
        alerts.append('策略多样性偏低（最小距离 %.3f < 0.10），接近塌缩' % dv)
    if dv < 0.06:
        alerts.append('策略多样性塌缩（最小距离 %.3f < 0.06），四家趋同' % dv)
    return alerts


def evolve_profiles(prev, fit, sigma, rng):
    """差分进化：精英保留 + DE/current-to-best + 高斯变异。"""
    ranked = sorted(NAMES, key=lambda n: fit[n], reverse=True)
    elite, second = ranked[0], ranked[1]
    new = {elite: dict(prev[elite]), second: dict(prev[second])}
    base = prev[elite]
    for n in (NAMES[0], NAMES[1], NAMES[2], NAMES[3]):
        if n in new:
            continue
        # DE: mutant = a + F*(b-c) 再叠加朝精英的牵引
        a, b, c = (random.choice(NAMES) for _ in range(3))
        F = 0.5
        child = {}
        for k in PARAM_KEYS:
            val = prev[a][k] + F * (prev[b][k] - prev[c][k])
            val = 0.85 * val + 0.15 * base[k]
            val += rng.gauss(0, sigma)
            child[k] = val
        new[n] = clamp(child)
    return new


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
        merged[n] = d
    return merged


def run_generation(gen, args, profiles, prev_best_fit):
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
    print('[gen%d] 开赛 %d 局（%d 进程并行: %s）...'
          % (gen, total_rounds, len(plan), plan), flush=True)

    procs, shard_paths = [], []
    sim = str(Path(__file__).resolve().parent / 'evo_sim.py')
    for i, cnt in enumerate(plan):
        shard_out = gen_dir / ('games.shard%d.jsonl' % i)
        shard_paths.append(shard_out)
        cmd = [sys.executable, sim,
               '--gen', str(gen), '--rounds', str(cnt),
               '--seed', str(args.seed + gen * 1000 + i * 10000),
               '--out', str(shard_out), '--config', str(cfg),
               '--model-url', args.model_url]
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
    Path(str(out) + '.summary.json').write_text(
        json.dumps(summ, ensure_ascii=False, indent=1), encoding='utf-8')
    summary = summ['summary']
    fit = fitness(summary)
    alerts = check_red_lines(summary, profiles)
    best = max(NAMES, key=lambda n: fit[n])
    record = {'gen': gen, 'fitness': fit, 'summary': summary,
              'profiles': profiles, 'diversity': diversity(profiles),
              'best': best, 'alerts': alerts,
              'elapsed': time.strftime('%H:%M:%S')}
    # 监督：适应度回退
    if prev_best_fit is not None and fit[best] < prev_best_fit - 0.25:
        alerts.append('精英适应度回退 %.2f → %.2f（超 0.25）'
                      % (prev_best_fit, fit[best]))
        record['alerts'] = alerts
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generations', type=int, default=8)
    ap.add_argument('--rounds-per-gen', type=int, default=200)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--work', default='/home/sine/mjtrain/evo')
    ap.add_argument('--model-url', default='http://127.0.0.1:8181/v1/chat/completions')
    ap.add_argument('--gen-timeout', type=int, default=3600)
    ap.add_argument('--start-gen', type=int, default=0,
                    help='从第几代开始（跳过已完成的代，配合已落盘 summary 续跑）')
    ap.add_argument('--workers', type=int, default=4,
                    help='每代并行对局进程数（默认 4，服务已支持并发）')
    args = ap.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    log = work / 'evolution.jsonl'
    profiles = {k: dict(v) for k, v in SEEDS_CONFIG.items()}
    prev_best_fit = None
    prev_good = None
    sigma = 0.12
    # 续跑：载入已完成代的 config 与适应度基线
    if args.start_gen > 0:
        # 优先用顶层 config（存的是 gen+1 待用参数），否则退回上一代目录
        top_cfg = work / 'config.json'
        loaded = None
        if top_cfg.exists():
            d = json.loads(top_cfg.read_text(encoding='utf-8'))
            if d.get('gen', 0) >= args.start_gen:
                loaded = d.get('profiles')
        if loaded is None:
            prev_cfg = work / ('gen%02d' % (args.start_gen - 1)) / 'config.json'
            if prev_cfg.exists():
                loaded = json.loads(prev_cfg.read_text(encoding='utf-8')).get('profiles')
        if loaded:
            profiles = loaded
        if log.exists():
            done = [json.loads(x) for x in log.read_text(encoding='utf-8').splitlines() if x.strip()]
            if done:
                last = done[-1]
                prev_best_fit = last['fitness'][last['best']]

    for gen in range(args.start_gen, args.start_gen + args.generations):
        rec = run_generation(gen, args, profiles, prev_best_fit)
        if rec is None:
            print('[gen%d] 中止（对局失败）' % gen, flush=True)
            break
        with open(log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print('[gen%d] 最佳=%s 适应度%.3f 多样性%.3f 告警%d'
              % (gen, rec['best'], rec['fitness'][rec['best']],
                 rec['diversity'], len(rec['alerts'])), flush=True)
        for a in rec['alerts']:
            print('   ⚠ ' + a, flush=True)
        # 监督纠偏（分级）：多样性偏低只增变异不回滚；行为红线/适应度回退才回滚
        div_alerts = [a for a in rec['alerts'] if '多样性' in a and '塌缩' not in a]
        hard_alerts = [a for a in rec['alerts'] if a not in div_alerts]
        if hard_alerts:
            if prev_good is not None:
                print('   ↩ 硬告警 → 回滚到上一代参数 + 增大变异', flush=True)
                profiles = copy.deepcopy(prev_good)
                sigma = min(0.25, sigma * 1.5)
            else:
                profiles = {k: dict(v) for k, v in SEEDS_CONFIG.items()}
                sigma = 0.15
            prev_good = copy.deepcopy(profiles)
        elif div_alerts:
            print('   ↗ 多样性偏低 → 保留精英 + 大幅增变异打散', flush=True)
            sigma = min(0.30, sigma * 1.8)
            prev_good = copy.deepcopy(profiles)
            profiles = evolve_profiles(profiles, rec['fitness'], sigma,
                                       random.Random(args.seed + gen))
        else:
            prev_good = copy.deepcopy(profiles)
            sigma = max(0.04, sigma * 0.85)
            profiles = evolve_profiles(profiles, rec['fitness'], sigma,
                                       random.Random(args.seed + gen))
        prev_best_fit = rec['fitness'][rec['best']]
        # 写最新 config（供看板/部署读取）
        (work / 'config.json').write_text(
            json.dumps({'gen': gen + 1, 'profiles': profiles},
                       ensure_ascii=False, indent=1), encoding='utf-8')
    print('===== 进化完成，轨迹 %s =====' % log, flush=True)


if __name__ == '__main__':
    main()
