"""蒸馏编码器 CPU 延迟基准（服务器执行）。"""
import time
import numpy as np
import torch
from train_encoder import Encoder

ck = torch.load("encoder/model_mortal.pt", map_location="cpu")
m = Encoder()
m.load_state_dict(ck["model"])
m.eval()
print("acc(mortal-val):", ck["acc"], "params:", ck["params"])

d = np.load("encoder/data_mortal.npz")
X = [torch.tensor(d[k], dtype=torch.float32)[:2000] for k in
     ("X_tiles", "X_scalar", "X_cand", "X_candmeta")]

torch.set_num_threads(1)
with torch.no_grad():
    for _ in range(50):
        m(*[t[:1] for t in X])
    t0 = time.time()
    for _ in range(2000):
        m(*[t[:1] for t in X])
    print("CPU single (1 thread): %.3f ms/decision" % ((time.time() - t0) / 2000 * 1000))

    t0 = time.time()
    for i in range(0, 2000, 256):
        m(*[t[i:i + 256] for t in X])
    print("CPU batch256 (1 thread): %.3f ms/decision" % ((time.time() - t0) / 2000 * 1000))
