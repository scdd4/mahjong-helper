"""Mortal Q值集成决策服务（298k + S42，mean z-score 融合）。

部署在 Spark arm64。接收 Mortal 原生 obs/mask 数组，返回集成决策。
与 _dev/ensemble_engine.py 完全同构（评测中统计显著超越原版 298k）。

接口：
  POST /v1/mjai  （推荐，最简单：直接发 mjai 事件流，服务端重建状态）
    {"seat": 0, "events": [{"type":"start_game",...}, {"type":"tsumo",...}, ...]}
    返回 {"tile": "2m", "action_index": 5, "legal_tiles": [...], "q_values": [...]}
  POST /v1/decide  （原生 obs/mask，供高级用户）
    {"obs": [[...1012x34...]], "masks": [[...46...]], "invisible_obs": null}
    返回 {"actions": [...], "q_values": [...], "masks": [...]}
  POST /v1/chat/completions  （受限候选决策，兼容 jev_decision 调用方）
    {"candidates": ["1m", ...], "obs": [...], "masks": [...]}
    返回 choices[0].message.content = 选中候选字母 A-N

用法（Spark）：
  /home/user/miniconda3/envs/mjtrain/bin/python -u serve_ensemble.py \
    --port 8181 --device cpu
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

import sys
sys.path.insert(0, "/home/user/mj-mortal/serve")
sys.path.insert(0, "/home/user/mj-mortal/Mortal-main")
sys.path.insert(0, "/home/user/mj-mortal")

from mortal.model import Brain, DQN
from mortal.engine import MortalEngine
from ensemble_engine import EnsembleEngine
from libriichi.state import PlayerState

MODEL_NAME = "mortal-ensemble-298k-s42-w37"


def tile_name(idx):
    """动作索引 → 可读名称。Mortal 46 维动作空间：
    0-33 弃牌(34种) | 34-36 kan choice | 37 riichi | 38-40 chi
    41 pon | 42 kan decide | 43 agari | 44 ryukyoku | 45 pass
    """
    if idx < 27:
        return str(idx % 9 + 1) + "mps"[idx // 9]
    if idx < 34:
        return str(idx - 26) + "z"
    special = {34: "kan", 35: "kan", 36: "kan", 37: "riichi",
               38: "chi", 39: "chi", 40: "chi", 41: "pon",
               42: "kan", 43: "agari", 44: "ryukyoku", 45: "pass"}
    return special.get(idx, "unknown:%d" % idx)
PATHS = {
    "298k": "/home/user/mj-mortal/mortal_298k.pth",
    "s42": "/home/user/mj-mortal/s42-inference.pth",
}
LOCK = threading.Lock()
ENGINE = None
DEVICE = None


def load_engine(path, dev, name):
    state = torch.load(path, weights_only=True, map_location=torch.device("cpu"))
    cfg = state.get("config")
    v = cfg["control"].get("version", 1) if cfg else 4
    c = cfg["resnet"]["conv_channels"] if cfg else 192
    b = cfg["resnet"]["num_blocks"] if cfg else 40
    brain = Brain(version=v, conv_channels=c, num_blocks=b).eval()
    dqn = DQN(version=v).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    return MortalEngine(brain, dqn, is_oracle=False, version=v,
                        device=torch.device(dev), enable_amp=(dev != "cpu"),
                        enable_rule_based_agari_guard=True, name=name)


def init(device):
    global ENGINE, DEVICE
    DEVICE = device
    t0 = time.perf_counter()
    engines = [load_engine(PATHS[n], device, "e" + n) for n in ("298k", "s42")]
    # 权重 0.3/0.7：24000局严格A/B验证 rank 2.4722 (z=-4.90)，显著优于等权 2.4831
    ENGINE = EnsembleEngine(engines, mode="mean", weights=[0.3, 0.7])
    print("loaded 298k+s42 (mean, w=0.3/0.7) in %.1fs, device=%s" % (time.perf_counter() - t0, device), flush=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/v1/models", "/health"):
            self._send({"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if self.path not in ("/v1/decide", "/v1/chat/completions", "/v1/mjai"):
            return self._send({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n))

            if self.path == "/v1/mjai":
                # 从 mjai 事件流重建状态 → 集成决策
                seat = int(payload.get("seat", 0))
                events = payload["events"]
                ps = PlayerState(seat)
                last_cans = None
                for ev in events:
                    last_cans = ps.update(json.dumps(ev, ensure_ascii=False))
                obs, mask = ps.encode_obs(4, False)
                obs_arr = np.asarray(obs, dtype=np.float32)
                mask_arr = np.asarray(mask, dtype=bool)
                t0 = time.perf_counter()
                with LOCK:
                    actions, q_values, out_masks, _ = ENGINE.react_batch(
                        [obs_arr], [mask_arr], None)
                elapsed = (time.perf_counter() - t0) * 1000
                idx = int(actions[0])
                legal_idx = np.where(mask_arr)[0].tolist()
                return self._send({
                    "tile": tile_name(idx),
                    "action_index": idx,
                    "legal_tiles": [tile_name(i) for i in legal_idx],
                    "q_values": q_values[0],
                    "can_discard": bool(last_cans.can_discard) if last_cans else False,
                    "model": MODEL_NAME,
                    "_elapsed_ms": round(elapsed, 2),
                })

            obs = np.asarray(payload["obs"], dtype=np.float32)
            masks = np.asarray(payload["masks"], dtype=bool)
            inv = payload.get("invisible_obs")
            inv_arr = None if inv is None else np.asarray(inv, dtype=np.float32)
            if obs.ndim == 3:
                obs = [obs[i] for i in range(obs.shape[0])]
                masks = [masks[i] for i in range(masks.shape[0])]
                if inv_arr is not None:
                    inv_arr = [inv_arr[i] for i in range(inv_arr.shape[0])]
            else:
                obs = [obs]
                masks = [masks]
                if inv_arr is not None:
                    inv_arr = [inv_arr]
            t0 = time.perf_counter()
            with LOCK:
                actions, q_values, out_masks, _ = ENGINE.react_batch(obs, masks, inv_arr)
            elapsed = (time.perf_counter() - t0) * 1000

            if self.path == "/v1/decide":
                return self._send({
                    "actions": actions,
                    "q_values": q_values,
                    "masks": out_masks,
                    "model": MODEL_NAME,
                    "_elapsed_ms": round(elapsed, 2),
                })

            # chat/completions 兼容层：把动作索引映射到候选字母
            candidates = payload.get("candidates") or []
            idx = int(actions[0])
            letter = chr(ord("A") + idx) if 0 <= idx < 14 else "A"
            content = letter if idx < len(candidates) else letter
            self._send({
                "id": "cmpl-%d" % int(time.time() * 1000),
                "object": "chat.completion",
                "model": MODEL_NAME,
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(candidates), "completion_tokens": 1,
                          "total_tokens": len(candidates) + 1},
                "_elapsed_ms": round(elapsed, 2),
            })
        except Exception as exc:
            self._send({"error": {"message": repr(exc), "type": "server_error"}}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8181)
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda:0（GPU 已被 strata 占用，默认 cpu）")
    args = ap.parse_args()
    init(args.device)
    print("listening on 0.0.0.0:%d" % args.port, flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
