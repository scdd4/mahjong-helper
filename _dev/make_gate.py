"""Level-K gating: train a lightweight router that picks which teacher to trust.

Supervision: for each (obs, human_action), determine which teacher's greedy
action matches the human expert. Train a small MLP on obs-pooled features to
predict the best teacher. Pure supervised, no RL, no NaN risk.

The gate outputs per-teacher weights; at inference, Q values are blended
with those weights (soft routing). If gate is uncertain, falls back to w37.
"""
import sys
train_src = '''def train():
    import prelude
    import os, sys, time, torch, random
    from torch import nn
    from torch.utils.data import DataLoader
    from dataloader import FileDatasetsIter, worker_init_fn
    from model import Brain, DQN
    from config import config
    from libriichi.consts import obs_shape

    dev = torch.device('cuda:0')
    v = config['control']['version']
    batch_size = 256

    # load teachers
    teachers = []
    for p in ['/home/sine/mortal-stage/mortal_298k.pth',
              '/home/sine/mortal-stage/s42-inference.pth',
              '/home/sine/mortal-stage/mortal_582500.pth']:
        s = torch.load(p, map_location='cpu', weights_only=True)
        b = Brain(version=v, conv_channels=192, num_blocks=40).eval().to(dev)
        d = DQN(version=v).eval().to(dev)
        b.load_state_dict(s['mortal']); d.load_state_dict(s['current_dqn'])
        teachers.append((b, d))

    # gate network: pool obs over 34 positions -> 1012 features, tiny MLP -> 3 logits
    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(1012, 256), nn.ReLU(),
                nn.Linear(256, 64), nn.ReLU(),
                nn.Linear(64, 3),
            )
        def forward(self, obs):
            # obs: [B, 1012, 34]; mean+max pool over tile axis
            f = torch.cat([obs.mean(-1), obs.amax(-1)], -1)  # [B, 2024]
            return self.net(f)
    gate = Gate().to(dev)
    gate_in = 2024
    gate.net[0] = nn.Linear(gate_in, 256).to(dev)

    import torch.optim as optim
    opt = optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()

    idx = torch.load('/home/sine/mortal-rl/file_index.pth', weights_only=True)
    files = idx['file_list'][:12000]  # subset for speed
    ds = FileDatasetsIter(version=v, file_list=files, pts=config['env']['pts'],
                          file_batch_size=15, num_epochs=1)
    loader = iter(DataLoader(ds, batch_size=batch_size, num_workers=0))

    steps = 0; correct = 0; total = 0
    t0 = time.time()
    for batch in loader:
        obs, actions, masks = batch[0], batch[1], batch[2]
        obs = obs.to(dtype=torch.float32, device=dev)
        actions = actions.to(dtype=torch.long, device=dev)
        masks = masks.to(dtype=torch.bool, device=dev)
        with torch.no_grad():
            votes = []
            for b, d in teachers:
                phi = b(obs)
                q = d(phi, masks)
                pred = q.argmax(-1)
                votes.append(pred)
            votes = torch.stack(votes, 1)  # [B, 3]
            # label: which teacher matches human action
            match = (votes == actions.unsqueeze(1))  # [B,3]
            # if none match, label = teacher with min |q - q_before|? fallback to s42 (idx1)
            label = match.float().argmax(-1)
            none_match = ~match.any(-1)
            label[none_match] = 1
        logits = gate(obs)
        loss = ce(logits, label)
        opt.zero_grad(); loss.backward(); opt.step()
        correct += (logits.argmax(-1) == label).sum().item(); total += len(label)
        steps += 1
        if steps % 200 == 0:
            print(f'step {steps} loss {loss.item():.4f} gate_acc {correct/total:.4f} '
                  f'elapsed {time.time()-t0:.0f}s', flush=True)
        if steps >= 2000:
            break
    out = '/home/sine/mortal-stage/gate.pth'
    torch.save({'gate': gate.state_dict(), 'acc': correct/total, 'steps': steps}, out)
    print('SAVED', out, 'acc', correct/total, flush=True)

if __name__ == '__main__':
    train()
'''
open('/home/sine/mortal-stage/Mortal-main/mortal/train_gate.py', 'w').write(train_src)
print('WROTE train_gate.py')
