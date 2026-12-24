"""生成 train_ppo_kl.py：在 train_ppo.py 基础上加入 KL 正则锚定到冻结的教师策略。
根因修复：此前 PPO 用高探索+无KL，策略漂移崩溃。现在低探索+KL锚定。
"""
import base64, sys
sys.path.insert(0, "C:/Users/11952/Documents/deepseek-harness/default-workspace/mahjong-helper/_dev")
from sine_ssh import run

REMOTE_READ = "/home/sine/anaconda3/bin/python -c \"print(open('/home/sine/mortal-stage/Mortal-main/mortal/train_ppo.py').read())\""
rc, src, err = run(REMOTE_READ, timeout=60)
if rc != 0 or not src.strip():
    print("READ FAILED", rc, err[:500]); sys.exit(1)

# 1) 增加超参读取
anchor = "    ppo_entropy_coef = config['ppo']['entropy_coef']\n"
add = anchor + "    ppo_kl_coef = config['ppo']['kl_coef']\n    teacher_file = config['ppo']['teacher_state_file']\n"
if anchor not in src:
    print("ANCHOR1 NOT FOUND"); sys.exit(2)
src = src.replace(anchor, add, 1)

# 2) 在 test_player 初始化后加载 teacher（冻结）
anchor2 = "    test_player = TestPlayer()\n"
teacher_init = """    test_player = TestPlayer()

    # ---- frozen teacher for KL anchor ----
    teacher_mortal = Brain(version=version, **config['resnet']).to(device).eval()
    teacher_dqn = DQN(version=version).to(device).eval()
    teacher_state = torch.load(teacher_file, weights_only=True, map_location=device)
    teacher_mortal.load_state_dict(teacher_state['mortal'])
    teacher_dqn.load_state_dict(teacher_state['current_dqn'])
    for p in chain(teacher_mortal.parameters(), teacher_dqn.parameters()):
        p.requires_grad_(False)
    logging.info(f'teacher loaded from {teacher_file} (frozen)')
"""
if anchor2 not in src:
    print("ANCHOR2 NOT FOUND"); sys.exit(3)
src = src.replace(anchor2, teacher_init, 1)

# 3) 在 entropy_loss 后、CQL 前插入 KL 计算
anchor3 = "                entropy_loss = -entropy * ppo_entropy_coef\n"
kl_block = """                entropy_loss = -entropy * ppo_entropy_coef

                # KL(pi_theta || pi_teacher) anchor - numerically stable
                # compute softmax over masked logits only (no -inf leak)
                with torch.no_grad():
                    teacher_phi = teacher_mortal(obs)
                    teacher_q_raw = teacher_dqn.net(teacher_phi) if teacher_dqn.version == 4 else None
                if teacher_dqn.version == 4:
                    tv, ta = teacher_q_raw.split((1, ACTION_SPACE), dim=-1)
                    ta_sum = ta.masked_fill(~masks, 0.).sum(-1, keepdim=True)
                    ta_mean = ta_sum / masks.sum(-1, keepdim=True)
                    teacher_logits = (tv + ta - ta_mean) / ppo_temp
                else:
                    teacher_logits = teacher_q_raw / ppo_temp
                teacher_logits = teacher_logits.masked_fill(~masks, -1e9)
                teacher_probs = torch.softmax(teacher_logits, dim=-1)
                teacher_log_probs = torch.log_softmax(teacher_logits, dim=-1)
                kl_div = (probs * (safe_log_probs - teacher_log_probs)).masked_fill(~masks, 0.).sum(-1).mean()
                kl_div = torch.nan_to_num(kl_div, nan=0.0, posinf=0.0, neginf=0.0)
"""
if anchor3 not in src:
    print("ANCHOR3 NOT FOUND"); sys.exit(4)
src = src.replace(anchor3, kl_block, 1)

# 3b) ensure ACTION_SPACE import
imp_anchor = "    from libriichi.consts import obs_shape\n"
if imp_anchor in src and "from libriichi.consts import obs_shape, ACTION_SPACE" not in src:
    src = src.replace(imp_anchor, "    from libriichi.consts import obs_shape, ACTION_SPACE\n", 1)

# 3c) remove CQL computation (incompatible with PPO, causes NaN via -inf logsumexp)
cql_anchor = "                cql_loss = q_out.logsumexp(-1).mean() - q.mean()\n"
if cql_anchor in src:
    src = src.replace(cql_anchor, "                cql_loss = torch.zeros((), device=device)  # disabled: PPO incompatible\n", 1)

# 3d) policy loss uses standard softmax (temp=1.0) for stable gradients.
#     KL anchor controls policy quality; low-temp would explode log_prob scale.

# 4) 在 loss sum 加入 kl
anchor4 = "                    entropy_loss,\n                    cql_loss * min_q_weight,\n"
src = src.replace(anchor4, "                    entropy_loss,\n                    kl_div * ppo_kl_coef,\n                    cql_loss * min_q_weight,\n", 1)

b64 = base64.b64encode(src.encode()).decode()
cmd = f"echo {b64} | base64 -d > /home/sine/mortal-stage/Mortal-main/mortal/train_ppo_kl.py && echo WROTE && grep -c 'kl_div' /home/sine/mortal-stage/Mortal-main/mortal/train_ppo_kl.py"
rc, o, e = run(cmd, timeout=60)
print("[exit]", rc); print(o)
if e.strip(): print("[stderr]", e[:500])
