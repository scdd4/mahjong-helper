# -*- coding: utf-8 -*-
"""自对弈蒸馏数据生成：档案最优策略 × 4 座位自对弈，胜者决策落盘为训练样本。

防跑偏设计（用户要求：不爆炸、不大误差、不进牛角尖）：
  1. 胜者过滤：只保留最终名次前 2 的座位的决策（模仿赢家，不放大输家错误）
  2. 一致性统计：记录模型原始选择 vs 融合后最终选择，两者不一致比例会打印
     （比例过高说明规则分在硬拽模型，蒸馏会教出拧巴行为——监督指标）
  3. 去重：(prompt, letter) 哈希去重，防同一局面重复灌入导致过拟合
  4. system 剥离策略画像后缀 → 与人类数据/生产同分布（plain SYSTEM）
  5. 杠/鸣牌决策不采集（人类数据只有弃牌字母，保持标签空间一致）

用法（服务器）：
    python selfplay_distill.py --out /home/sine/mjtrain/data/sp-shard0.jsonl \
        --rounds 60 --seed 101 --archive /home/sine/mjtrain/evo/archive.jsonl \
        --model-url http://127.0.0.1:8181/v1/chat/completions
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.request as ur
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/sine/spbench')

import evo_sim  # noqa: E402
from evo_sim import Game, Strategy, kcode, kind_of  # noqa: E402
from jev_decision import SYSTEM  # noqa: E402

# ---------------- HTTP 层捕获（不改 evo_sim 决策逻辑） ----------------
REC = {}
_orig_build_opener = ur.build_opener


class _Cap:
    def __init__(self, op):
        self.op = op

    def open(self, req, timeout=15):
        try:
            REC['payload'] = json.loads(req.data.decode('utf-8'))
        except Exception:
            REC['payload'] = None
        data = self.op.open(req, timeout=timeout).read()
        try:
            ch = json.loads(data)['choices'][0]
            REC['model_letter'] = (ch['message']['content'] or '').strip().upper()
            REC['ok'] = True
        except Exception:
            REC['ok'] = False
        return io.BytesIO(data)


def _build_opener_hook(*a, **k):
    return _Cap(_orig_build_opener(*a, **k))


ur.build_opener = _build_opener_hook

# ---------------- decide 包装：记录 (prompt, 最终字母) ----------------
REC_LIST = []
LETTER_RE = re.compile(r'^([A-N])=([0-9][mpsz])', re.M)  # 候选行可带（向听,进张）后缀


def _letter_for(prompt, tile_code):
    for m in LETTER_RE.finditer(prompt):
        if m.group(2) == tile_code:
            return m.group(1)
    return None


_orig_decide = Strategy.decide


def _dec(self, game, seat, hand14):
    REC.clear()
    act, tile = _orig_decide(self, game, seat, hand14)
    if act == 'discard' and REC.get('ok') and REC.get('payload'):
        msgs = REC['payload']['messages']
        user = msgs[1]['content']
        final_letter = _letter_for(user, kcode(kind_of(tile)))
        if final_letter:
            REC_LIST.append({
                'seat': seat, 'profile': self.name,
                'prompt': user, 'letter': final_letter,
                'model_letter': REC.get('model_letter', '')[:1],
            })
    return act, tile


Strategy.decide = _dec


def load_top_profiles(archive_path, k=4):
    """档案按 fit 取前 k 个互不相同的参数组（距离>0.05 去重）。"""
    arc = [json.loads(l) for l in open(archive_path, encoding='utf-8') if l.strip()]
    arc.sort(key=lambda a: a['fit'], reverse=True)
    out = []

    def pdist(a, b):
        return sum(abs(a[k2] - b[k2]) for k2 in a) ** 0.5

    for a in arc:
        if all(pdist(a['params'], p) > 0.05 for p in out):
            out.append(a['params'])
        if len(out) >= k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--archive', required=True)
    ap.add_argument('--model-url', default='http://127.0.0.1:8181/v1/chat/completions')
    args = ap.parse_args()

    top = load_top_profiles(args.archive)
    names = ['甲', '乙', '丙', '丁']
    policies = {n: Strategy(n, top[i % len(top)], args.model_url)
                for i, n in enumerate(names)}
    rng = random.Random(args.seed)
    seen = set()
    fh = open(args.out, 'w', encoding='utf-8')
    n_all = n_keep = n_diff = 0
    for r in range(args.rounds):
        REC_LIST.clear()
        offset = r % 4
        seats = [names[(offset + i) % 4] for i in range(4)]
        game = Game(rng, seats, policies)
        result = game.play()
        sc = result['scores']
        order = sorted(range(4), key=lambda x: -sc[x])
        keep = {s for s in range(4) if order.index(s) < 2}   # 前2名
        gid = 'sp%d-%d' % (args.seed, r)
        for rec in REC_LIST:
            n_all += 1
            if rec['model_letter'] != rec['letter']:
                n_diff += 1
            if rec['seat'] not in keep:
                continue
            key = hashlib.md5((rec['prompt'] + rec['letter']).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            n_keep += 1
            fh.write(json.dumps({'prompt': rec['prompt'], 'letter': rec['letter'],
                                 'kind': 'selfplay', 'game_id': gid,
                                 'profile': rec['profile']},
                                ensure_ascii=False) + '\n')
        fh.flush()
        if (r + 1) % 10 == 0:
            print('[sp seed%d %d/%d] 样本%d 融合改写率%.1f%%' % (
                args.seed, r + 1, args.rounds, n_keep,
                100.0 * n_diff / max(1, n_all)), flush=True)
    fh.close()
    print('DONE seed=%d 总决策%d 保留%d 融合改写率%.1f%%' % (
        args.seed, n_all, n_keep, 100.0 * n_diff / max(1, n_all)), flush=True)


if __name__ == '__main__':
    main()
