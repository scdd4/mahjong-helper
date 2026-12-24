"""在服务器上生成 train_ppo.py：基于 train.py，将 DQN loss 替换为 PPO/REINFORCE + entropy + CQL。"""
import base64, sys
sys.path.insert(0, "C:/Users/11952/Documents/deepseek-harness/default-workspace/mahjong-helper/_dev")
from sine_ssh import run

REMOTE_READ = "/home/sine/anaconda3/bin/python -c \"print(open('/home/sine/mortal-stage/Mortal-main/mortal/train.py').read())\""
rc, src, err = run(REMOTE_READ, timeout=60)
if rc != 0 or not src.strip():
    print("READ FAILED", rc, err[:500]); sys.exit(1)

old = """            with torch.autocast(device.type, enabled=enable_amp):
                phi = mortal(obs)
                q_out = dqn(phi, masks)
                q = q_out[range(batch_size), actions]
                dqn_loss = 0.5 * mse(q, q_target_mc)
                cql_loss = 0
                if not online:
                    cql_loss = q_out.logsumexp(-1).mean() - q.mean()

                next_rank_logits, = aux_net(phi)
                next_rank_loss = ce(next_rank_logits, player_ranks)

                loss = sum((
                    dqn_loss,
                    cql_loss * min_q_weight,
                    next_rank_loss * next_rank_weight,
                ))"""

new = """            with torch.autocast(device.type, enabled=enable_amp):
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
                dqn_loss = policy_loss"""

if old not in src:
    print("PATTERN NOT FOUND"); sys.exit(2)

src2 = src.replace(old, new)

# add hyperparam reads after min_q_weight line
anchor = "    min_q_weight = config['cql']['min_q_weight']\n"
add = anchor + "    ppo_temp = config['ppo']['temp']\n    ppo_entropy_coef = config['ppo']['entropy_coef']\n"
if anchor not in src2:
    print("ANCHOR NOT FOUND"); sys.exit(3)
src2 = src2.replace(anchor, add, 1)

# stats: add entropy/policy logging
old_stats = """                stats['dqn_loss'] += dqn_loss
                if not online:
                    stats['cql_loss'] += cql_loss
                stats['next_rank_loss'] += next_rank_loss"""
new_stats = """                stats['dqn_loss'] += dqn_loss
                stats['cql_loss'] += cql_loss
                stats['next_rank_loss'] += next_rank_loss"""
src2 = src2.replace(old_stats, new_stats, 1)

# tensorboard cql always
src2 = src2.replace("                if not online:\n                    writer.add_scalar('loss/cql_loss', stats['cql_loss'] / save_every, steps)\n",
                    "                writer.add_scalar('loss/cql_loss', stats['cql_loss'] / save_every, steps)\n", 1)

b64 = base64.b64encode(src2.encode()).decode()
cmd = f"echo {b64} | base64 -d > /home/sine/mortal-stage/Mortal-main/mortal/train_ppo.py && echo WROTE && wc -l /home/sine/mortal-stage/Mortal-main/mortal/train_ppo.py"
rc, o, e = run(cmd, timeout=60)
print("[exit]", rc)
print(o)
if e.strip(): print("[stderr]", e[:500])
