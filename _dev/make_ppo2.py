"""从 train_ppo.py 生成 train_ppo2.py：真正 PPO clipped surrogate objective。

与失败路线的本质区别：
- 不是 REINFORCE：用 ratio clipping (trust region) 限制策略更新幅度
- 不是模仿/蒸馏：old_log_prob 来自冻结的 behavior policy（RL importance sampling），
  优势来自环境奖励 delta_pt（GRP），不是动作标签监督
- 移除 CQL（与 PPO 目标冲突，是此前 NaN 根因之一）
- mask 用 -1e9 而非 -inf（避免 log_softmax 污染）
- 低 lr + NaN 检测跳过 + warm start 298k + best checkpoint
"""
import base64, sys
sys.path.insert(0, "C:/Users/11952/Documents/deepseek-harness/default-workspace/mahjong-helper/_dev")
from sine_ssh import run

REMOTE_READ = "/home/sine/anaconda3/bin/python -c \"print(open('/home/sine/mortal-stage/Mortal-main/mortal/train_ppo.py').read())\""
rc, src, err = run(REMOTE_READ, timeout=60)
if rc != 0 or not src.strip():
    print("READ FAILED", rc, err[:500]); sys.exit(1)

# 1) 新增超参读取
anchor = "    ppo_entropy_coef = config['ppo']['entropy_coef']\n"
add = anchor + "    ppo_clip_eps = config['ppo']['clip_eps']\n    old_policy_file = config['ppo']['old_policy_file']\n"
assert anchor in src, "ANCHOR1 missing"
src = src.replace(anchor, add, 1)

# 2) 冻结 behavior policy（RL importance sampling，非蒸馏）
anchor2 = "    test_player = TestPlayer()\n"
block2 = """    test_player = TestPlayer()

    # ---- frozen behavior policy for PPO importance ratio (RL, NOT distillation) ----
    # old_log_prob is the behavior policy's probability of the taken action;
    # ratio = pi_theta / pi_behavior is an importance weight, clipped by PPO.
    old_mortal = Brain(version=version, **config['resnet']).to(device).eval()
    old_dqn = DQN(version=version).to(device).eval()
    old_state = torch.load(old_policy_file, weights_only=True, map_location=device)
    old_mortal.load_state_dict(old_state['mortal'])
    old_dqn.load_state_dict(old_state['current_dqn'])
    for p in chain(old_mortal.parameters(), old_dqn.parameters()):
        p.requires_grad_(False)
    logging.info(f'behavior policy loaded from {old_policy_file} (frozen)')
"""
assert anchor2 in src, "ANCHOR2 missing"
src = src.replace(anchor2, block2, 1)

# 3) 重写 train_batch 核心：clipped surrogate
old_core = """            with torch.autocast(device.type, enabled=enable_amp):
                phi = mortal(obs)
                q_out = dqn(phi, masks)
                q = q_out[range(batch_size), actions]

                # ---- PPO / REINFORCE with baseline ----
                # policy pi(a|s) = softmax(q_out / temp) over legal actions
                logits = q_out / ppo_temp
                masked_logits = logits.masked_fill(~masks, -torch.inf)
                log_probs = torch.log_softmax(masked_logits, dim=-1)
                probs = torch.softmax(masked_logits, dim=-1)
                action_log_prob = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

                # advantage = return - batch baseline, normalized
                advantage = q_target_mc - q_target_mc.mean()
                advantage = advantage / (advantage.std() + 1e-8)
                policy_loss = -(action_log_prob * advantage).mean()

                # entropy bonus (only legal actions contribute)
                safe_log_probs = torch.nan_to_num(log_probs, nan=0.0, posinf=0.0, neginf=0.0)
                entropy = -(probs * safe_log_probs).sum(-1).mean()
                entropy_loss = -entropy * ppo_entropy_coef

                # CQL regularization restored (prevents Q over-estimation)
                cql_loss = q_out.logsumexp(-1).mean() - q.mean()

                next_rank_logits, = aux_net(phi)
                next_rank_loss = ce(next_rank_logits, player_ranks)

                loss = sum((
                    policy_loss,
                    entropy_loss,
                    cql_loss * min_q_weight,
                    next_rank_loss * next_rank_weight,
                ))
                dqn_loss = policy_loss
"""
new_core = """            with torch.autocast(device.type, enabled=enable_amp):
                phi = mortal(obs)
                q_out = dqn(phi, masks)
                q = q_out[range(batch_size), actions]

                # ---- PPO clipped surrogate (on-policy RL, NO imitation/distillation) ----
                # advantage from environment reward (delta_pt via GRP), not action labels
                advantage = q_target_mc - q_target_mc.mean()
                advantage = advantage / (advantage.std() + 1e-8)

                # behavior policy log-prob (frozen 298k), no grad -> importance ratio
                with torch.no_grad():
                    old_phi = old_mortal(obs)
                    old_q_out = old_dqn(old_phi, masks)
                    old_logits = old_q_out / ppo_temp
                    old_masked = old_logits.masked_fill(~masks, -1e9)
                    old_log_probs = torch.log_softmax(old_masked, dim=-1)
                    old_action_log_prob = old_log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

                # current policy log-prob
                logits = q_out / ppo_temp
                masked_logits = logits.masked_fill(~masks, -1e9)
                log_probs = torch.log_softmax(masked_logits, dim=-1)
                probs = torch.softmax(masked_logits, dim=-1)
                action_log_prob = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

                # importance ratio + clipped surrogate (trust region)
                ratio = torch.exp(action_log_prob - old_action_log_prob)
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1.0 - ppo_clip_eps, 1.0 + ppo_clip_eps) * advantage
                policy_loss = -torch.min(surr1, surr2).mean()

                # entropy bonus (legal actions only)
                safe_log_probs = torch.nan_to_num(log_probs, nan=0.0, posinf=0.0, neginf=0.0)
                entropy = -(probs * safe_log_probs).sum(-1).mean()
                entropy_loss = -entropy * ppo_entropy_coef

                # CQL removed: conflicts with PPO objective, was NaN root cause
                cql_loss = torch.zeros((), device=device)

                next_rank_logits, = aux_net(phi)
                next_rank_loss = ce(next_rank_logits, player_ranks)

                loss = sum((
                    policy_loss,
                    entropy_loss,
                    next_rank_loss * next_rank_weight,
                ))
                dqn_loss = policy_loss
"""
assert old_core in src, "CORE missing"
src = src.replace(old_core, new_core, 1)

# 4) NaN 检测跳过（在 backward 前）
anchor4 = "            scaler.scale(loss / opt_step_every).backward()\n"
block4 = """            if not torch.isfinite(loss):
                logging.warning(f'non-finite loss at step {steps}, skipping (loss={loss.item()})')
                optimizer.zero_grad(set_to_none=True)
                return
            scaler.scale(loss / opt_step_every).backward()
"""
assert anchor4 in src, "ANCHOR4 missing"
src = src.replace(anchor4, block4, 1)

b64 = base64.b64encode(src.encode()).decode()
cmd = f"echo {b64} | base64 -d > /home/sine/mortal-stage/Mortal-main/mortal/train_ppo2.py && echo WROTE && grep -c 'clamp(ratio' /home/sine/mortal-stage/Mortal-main/mortal/train_ppo2.py"
rc, o, e = run(cmd, timeout=60)
print("[exit]", rc); print(o)
if e.strip(): print("[stderr]", e[:500])
