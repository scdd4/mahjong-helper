"""4B 真人裁决器 OpenAI 兼容服务（transformers 本地推理，端口 8180）。

与 strata/Jev 生产接口对齐：
- messages（system+user）、temperature=0、max_tokens=1、
  logprobs=true、top_logprobs=N、allowed_token_ids=[候选token]
- 思考关闭（受限单 token 下思考边际价值≈0，实验结论）。

用法（Spark）：
  /home/user/miniconda3/envs/mjtrain/bin/python -u serve_4b.py \
    --model /home/user/mahjong_train/out-human-4b-sine/merged \
    --port 8180
"""
import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = None
MODEL_NAME = 'mahjong-human-4b'
tok = None
model = None
LOCK = threading.Lock()


def OpenAIErr(code, msg):
    return {'error': {'message': msg, 'type': 'server_error', 'code': code}}


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ('/v1/models', '/health'):
            self._send({'object': 'list',
                        'data': [{'id': MODEL_NAME, 'object': 'model'}]})
        else:
            self._send(OpenAIErr(404, 'not found'), 404)

    def do_POST(self):
        if self.path != '/v1/chat/completions':
            return self._send(OpenAIErr(404, 'not found'), 404)
        try:
            n = int(self.headers.get('Content-Length', 0))
            payload = json.loads(self.rfile.read(n))
            messages = payload.get('messages') or []
            allowed = payload.get('allowed_token_ids')
            want_logprobs = bool(payload.get('logprobs'))
            topn = int(payload.get('top_logprobs') or 8)
            max_tokens = int(payload.get('max_tokens') or 1)

            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            inputs = tok(text, return_tensors='pt').to(model.device)
            t0 = time.perf_counter()
            # 单 token 决策前向：bf16 权重只读，多线程并发安全（无 KV cache 写）
            with torch.no_grad():
                # 受限单 token 决策：一次前向取末位 logits，比 generate 更快更准
                out_len = inputs['input_ids'].shape[1]
                logits = model(**inputs).logits[0, -1]  # 下一 token 分布
                if allowed:
                    mask = torch.full_like(logits, float('-inf'))
                    mask[torch.tensor(allowed, device=logits.device)] = 0
                    logits = logits + mask
                logp = torch.log_softmax(logits.float(), dim=-1)
                top = torch.topk(logp, min(topn, logp.numel()))
                best = int(top.indices[0])
                letter = tok.decode([best]).strip()
                elapsed = time.perf_counter() - t0

            top_logprobs = [
                {'token': tok.decode([int(tid)]), 'logprob': float(lp)}
                for lp, tid in zip(top.values.tolist(), top.indices.tolist())
            ]
            choice = {
                'index': 0,
                'message': {'role': 'assistant', 'content': letter},
                'finish_reason': 'stop',
            }
            if want_logprobs:
                choice['logprobs'] = {'content': [
                    {'token': letter, 'logprob': float(top.values[0]),
                     'top_logprobs': top_logprobs}]}
            self._send({
                'id': 'cmpl-%d' % int(time.time() * 1000),
                'object': 'chat.completion', 'model': MODEL_NAME,
                'choices': [choice],
                'usage': {'prompt_tokens': out_len, 'completion_tokens': 1,
                          'total_tokens': out_len + 1},
                '_elapsed_ms': round(elapsed * 1000),
            })
        except Exception as exc:
            self._send(OpenAIErr(500, repr(exc)), 500)


def main():
    global MODEL_PATH, tok, model
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--port', type=int, default=8180)
    args = ap.parse_args()
    MODEL_PATH = args.model
    print('加载模型 %s ...' % args.model, flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    # 显式单卡加载：device_map='auto' 在小显存机上是先 CPU/meta 再搬运，
    # 会导致推理留在 CPU（21s/步）。4B bf16 共 8.7G，单卡直接放。
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16)
    model = model.to('cuda')
    model.eval()
    print('模型加载 %.1fs, 监听 :%d' % (time.perf_counter() - t0, args.port), flush=True)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
