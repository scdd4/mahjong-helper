"""生产口径端到端验证：走 HTTP 服务（strata 或 serve_4b），用 jev_decision.SYSTEM
+ benchmark 预构 prompt + allowed_token_ids 受限解码，跑真人基准 300 题。

证明部署链路（非独立 transformers 脚本）能复现微调模型的真实分数。

在 Spark 上运行：
  /home/user/miniconda3/envs/mjtrain/bin/python -u eval_prod_http.py \
    --url http://localhost:8180/v1/chat/completions \
    --bench /home/user/mahjong_train/data/human-benchmark.json \
    --out /home/user/mahjong_train/eval-prod-http.json
"""
import argparse
import json
import urllib.request

from jev_decision import SYSTEM, TOKEN_FIRST_ID, TOKEN_BASE, parse_logprobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--bench', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    cases = json.load(open(args.bench, encoding='utf-8'))['cases']
    if args.limit:
        cases = cases[:args.limit]

    results = []
    for i, c in enumerate(cases):
        cands = c['candidates']
        allowed = [TOKEN_FIRST_ID + k for k in range(len(cands))]
        payload = {
            'model': 'mahjong-human-4b',
            'messages': [{'role': 'system', 'content': SYSTEM},
                         {'role': 'user', 'content': c['prompt']}],
            'stream': False, 'max_tokens': 1,
            'logprobs': True, 'top_logprobs': len(allowed),
            'allowed_token_ids': allowed,
        }
        req = urllib.request.Request(
            args.url, data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        reply = json.loads(urllib.request.urlopen(req, timeout=60).read())
        choice = reply['choices'][0]
        tile, conf, probs = parse_logprobs(choice, cands)
        # 期望是字母；映射回 tile 对比
        exp_letter = c['answer_letter']
        exp_tile = cands[ord(exp_letter) - TOKEN_BASE] if 'A' <= exp_letter <= 'N' else exp_letter
        got_letter = (choice['message']['content'] or '').strip().upper()
        results.append({'id': c['id'], 'kind': c['kind'],
                        'got': got_letter, 'expected': exp_letter,
                        'got_tile': tile, 'passed': tile == exp_tile,
                        'conf': round(conf, 4)})
        if (i + 1) % 25 == 0:
            acc = sum(x['passed'] for x in results) / len(results)
            print('[%d/%d] acc=%.1f%%' % (i + 1, len(cases), acc * 100), flush=True)

    acc = sum(x['passed'] for x in results) / len(results)
    bykind = {}
    for x in results:
        bykind.setdefault(x['kind'], [0, 0])
        bykind[x['kind']][0] += x['passed']; bykind[x['kind']][1] += 1
    print('===== 生产HTTP口径 真人基准 =====')
    print('总: %d/%d = %.1f%%' % (sum(x['passed'] for x in results), len(results), acc * 100))
    for k, (p, n) in bykind.items():
        print('  %s: %d/%d = %.1f%%' % (k, p, n, 100 * p / n))
    json.dump({'accuracy': acc, 'bykind': bykind, 'results': results},
              open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
