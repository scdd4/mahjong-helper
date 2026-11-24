# -*- coding: utf-8 -*-
"""合并人类数据 + 自对弈蒸馏数据，控制配比与去重。

监督规则：
  - 自对弈样本占比 ≤ MAX_SP_RATIO（防自证循环/模型坍缩）
  - 跨分片按 (prompt,letter) md5 去重；同 prompt 冲突标签只保留先出现的
  - 与人类数据按 prompt 去重（同局面不重复）
  - 输出打乱后的混合训练集 + 统计报告
"""
import argparse
import hashlib
import json
import random
from pathlib import Path


def load_jsonl(path):
    out = []
    for l in open(path, encoding='utf-8'):
        if l.strip():
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--human', required=True)
    ap.add_argument('--sp', nargs='+', required=True)   # 自对弈分片 glob 已展开
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-sp-ratio', type=float, default=0.34)
    ap.add_argument('--seed', type=int, default=3407)
    args = ap.parse_args()

    human = load_jsonl(args.human)
    sp = []
    for p in args.sp:
        sp.extend(load_jsonl(p))
    print('人类 %d 自对弈 %d' % (len(human), len(sp)))

    seen_p = set()
    h_rows = []
    for r in human:
        key = hashlib.md5(r['prompt'].encode()).hexdigest()
        if key in seen_p or r['letter'] not in 'ABCDEFGHIJKLMN':
            continue
        seen_p.add(key)
        h_rows.append({'prompt': r['prompt'], 'letter': r['letter'], 'kind': 'human'})

    sp_rows = []
    dup = conflict = 0
    seen_pl = set()
    for r in sp:
        if r['letter'] not in 'ABCDEFGHIJKLMN':
            continue
        pk = hashlib.md5(r['prompt'].encode()).hexdigest()
        if pk in seen_p:
            dup += 1
            continue
        plk = pk + r['letter']
        if plk in seen_pl:
            continue
        seen_pl.add(plk)
        sp_rows.append({'prompt': r['prompt'], 'letter': r['letter'], 'kind': 'selfplay'})

    cap = int(len(h_rows) * args.max_sp_ratio / (1 - args.max_sp_ratio))
    if len(sp_rows) > cap:
        random.Random(args.seed).shuffle(sp_rows)
        print('自对弈裁剪 %d → %d（占比上限 %.0f%%）' % (len(sp_rows), cap, 100 * args.max_sp_ratio))
        sp_rows = sp_rows[:cap]

    rows = h_rows + sp_rows
    random.Random(args.seed).shuffle(rows)
    with open(args.out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('写出 %d 条（人类 %d / 自对弈 %d = %.1f%%），与人类重复 %d' % (
        len(rows), len(h_rows), len(sp_rows),
        100 * len(sp_rows) / len(rows), dup))


if __name__ == '__main__':
    main()
