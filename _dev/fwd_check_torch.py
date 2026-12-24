import numpy as np
import torch
from train_encoder import Encoder

d = np.load("fwd_check.npz")
ck = torch.load("encoder/model_mortal.pt", map_location="cpu")
m = Encoder()
m.load_state_dict(ck["model"])
m.eval()
with torch.no_grad():
    s, _ = m(torch.tensor(d["tiles"][None]), torch.tensor(d["sc"][None]),
             torch.tensor(d["cand"][None]), torch.tensor(d["cm"][None]))
print("torch scores:", np.round(s[0].numpy(), 4))
