"""Generate train_oracle.py from the clean train.py source.

Oracle Guiding (Suphx) implemented as OFFLINE supervised distillation:
  - Start from a strong normal checkpoint (s42), expand first conv layer
    with 217 zero-initialized oracle channels.
  - Train with gamma * invisible_obs, gamma anneals 1 -> 0 progressively.
  - At gamma=0 the oracle channels are dead; fold first-layer weights to
    produce a standard 1012-channel normal model for production.
  - Pure offline (human replay labels + MC return), NO online self-play,
    avoiding the NaN instability seen in the online RL attempts.
"""
import sys

SRC = "/home/sine/mortal-stage/Mortal-main/mortal/train.py"
DST = "/home/sine/mortal-stage/Mortal-main/mortal/train_oracle.py"

src = open(SRC).read()

# 1) imports: add oracle shape, copy, os already there
src = src.replace(
    "from libriichi.consts import obs_shape\n",
    "from libriichi.consts import obs_shape, oracle_obs_shape\n",
    1,
)

# 2) config keys for oracle schedule
anchor = "    version = config['control']['version']\n"
assert anchor in src
src = src.replace(
    anchor,
    anchor + """
    oracle_cfg = config['oracle']
    init_state = oracle_cfg['init_state']
    gamma_start_step = oracle_cfg['gamma_start_step']
    gamma_end_step = oracle_cfg['gamma_end_step']
    post_dropout_lr_factor = oracle_cfg['post_dropout_lr_factor']
    fold_output = oracle_cfg['fold_output']
""",
    1,
)

# 3) model: is_oracle=True Brain, and load init weights with first-layer expansion
anchor = "    mortal = Brain(version=version, **config['resnet']).to(device)\n"
assert anchor in src
src = src.replace(
    anchor,
    """    mortal = Brain(version=version, is_oracle=True, **config['resnet']).to(device)
    # load strong normal checkpoint, expand first conv layer with zero oracle channels
    init_sd = torch.load(init_state, map_location='cpu', weights_only=True)['mortal']
    key0 = 'encoder.net.0.weight'
    old_w = init_sd[key0]                      # [192, 1012, 3]
    n_oracle = oracle_obs_shape(version)[0]
    new_w = torch.zeros(old_w.shape[0], old_w.shape[1] + n_oracle, old_w.shape[2])
    new_w[:, :old_w.shape[1], :] = old_w
    init_sd[key0] = new_w
    mortal.load_state_dict(init_sd)
    logging.info(f'oracleBrain loaded from {init_state}, first layer expanded 1012 -> {old_w.shape[1]+n_oracle}')
""",
    1,
)

# 4) dataloader oracle=True
anchor = "            num_epochs = num_epochs,\n            enable_augmentation = enable_augmentation,\n"
assert anchor in src
src = src.replace(anchor, "            num_epochs = num_epochs,\n            oracle = True,\n            enable_augmentation = enable_augmentation,\n", 1)

# 5) batch unpack: add invisible_obs as 2nd field
old_unpack = """        def train_batch(obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks):
            nonlocal steps
            nonlocal idx
            nonlocal pb

            obs = obs.to(dtype=torch.float32, device=device)
"""
new_unpack = """        def train_batch(obs, invisible_obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks):
            nonlocal steps
            nonlocal idx
            nonlocal pb

            obs = obs.to(dtype=torch.float32, device=device)
            invisible_obs = invisible_obs.to(dtype=torch.float32, device=device)
"""
assert old_unpack in src
src = src.replace(old_unpack, new_unpack, 1)

# 6) gamma schedule + apply to forward
anchor = """            with torch.autocast(device.type, enabled=enable_amp):
                phi = mortal(obs)
                q_out = dqn(phi, masks)
"""
assert anchor in src
src = src.replace(
    anchor,
    """            # Oracle Guiding: og_gamma anneals 1 -> 0 (distinct from env discount 'gamma')
            if steps <= gamma_start_step:
                og_gamma = 1.0
            elif steps >= gamma_end_step:
                og_gamma = 0.0
            else:
                og_gamma = 1.0 - (steps - gamma_start_step) / (gamma_end_step - gamma_start_step)

            with torch.autocast(device.type, enabled=enable_amp):
                phi = mortal(obs, og_gamma * invisible_obs)
                q_out = dqn(phi, masks)
""",
    1,
)

# 7) lr drop to 1/10 once gamma reaches 0 (Suphx trick), applied once
anchor = "            scheduler.step()\n            pb.update(1)\n"
assert anchor in src
src = src.replace(
    anchor,
    """            scheduler.step()
            # Suphx trick: after full dropout, decay lr to 1/10 (once)
            if steps == gamma_end_step + 1 and not getattr(train_epoch, 'lr_dropped', False):
                for g in optimizer.param_groups:
                    g['lr'] = g['lr'] * post_dropout_lr_factor
                train_epoch.lr_dropped = True
                logging.info(f'gamma reached 0 at step {steps}, lr *= {post_dropout_lr_factor}')
            pb.update(1)
""",
    1,
)

# 8) on save: fold oracle weights to 1012 normal model when gamma==0
anchor = """                torch.save(state, state_file)
"""
assert anchor in src
src = src.replace(
    anchor,
    """                torch.save(state, state_file)
                # fold oracle first layer -> normal 1012-channel model, for A/B eval
                if og_gamma == 0.0:
                    normal_sd = {k: v.cpu().clone() for k, v in state['mortal'].items()}
                    normal_sd[key0] = normal_sd[key0][:, :old_w.shape[1], :].contiguous()
                    fold_state = {
                        'mortal': normal_sd,
                        'current_dqn': {k: v.cpu().clone() for k, v in state['current_dqn'].items()},
                        'aux_net': {k: v.cpu().clone() for k, v in state['aux_net'].items()},
                        'steps': steps,
                        'gamma': 0.0,
                        'config': config,
                    }
                    torch.save(fold_state, fold_output)
                    logging.info(f'folded normal model saved to {fold_output} at step {steps}')
""",
    1,
)

# 9) logging gamma in tensorboard
anchor = "                writer.add_scalar('hparam/lr', scheduler.get_last_lr()[0], steps)\n"
assert anchor in src
src = src.replace(anchor, anchor + "                writer.add_scalar('hparam/og_gamma', og_gamma, steps)\n", 1)

# 10) disable test_play (oracle model cannot be used by TestPlayer with normal obs)
old_tp = "                if steps % test_every == 0:\n                    stat = test_player.test_play(test_games // 4, mortal, dqn, device)\n"
assert old_tp in src
src = src.replace(old_tp, "                if False and steps % test_every == 0:  # disabled: oracle model needs invisible_obs\n                    stat = test_player.test_play(test_games // 4, mortal, dqn, device)\n", 1)

# 11) main data_loader loop unpack (add invisible_obs)
old_loop = """        for obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks in data_loader:
            bs = obs.shape[0]
            if bs != batch_size:
                remaining_obs.append(obs)
                remaining_actions.append(actions)
"""
new_loop = """        for obs, invisible_obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks in data_loader:
            bs = obs.shape[0]
            if bs != batch_size:
                remaining_obs.append(obs)
                remaining_invis.append(invisible_obs)
                remaining_actions.append(actions)
"""
assert old_loop in src
src = src.replace(old_loop, new_loop, 1)

# 12) remaining buffer: add remaining_invis list init
anchor = "        remaining_obs = []\n        remaining_actions = []\n"
assert anchor in src
src = src.replace(anchor, "        remaining_obs = []\n        remaining_invis = []\n        remaining_actions = []\n", 1)

# 13) remaining batch: cat invisible_obs and pass to train_batch
old_rem = """            obs = torch.cat(remaining_obs, dim=0)
            actions = torch.cat(remaining_actions, dim=0)
"""
new_rem = """            obs = torch.cat(remaining_obs, dim=0)
            invisible_obs = torch.cat(remaining_invis, dim=0)
            actions = torch.cat(remaining_actions, dim=0)
"""
assert old_rem in src
src = src.replace(old_rem, new_rem, 1)

old_call = """                train_batch(
                    obs[start:end],
                    actions[start:end],
"""
new_call = """                train_batch(
                    obs[start:end],
                    invisible_obs[start:end],
                    actions[start:end],
"""
assert old_call in src
src = src.replace(old_call, new_call, 1)

# 14) main-loop direct train_batch call (non-remaining path)
old_direct = "            train_batch(obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks)\n"
new_direct = "            train_batch(obs, invisible_obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks)\n"
assert old_direct in src
src = src.replace(old_direct, new_direct, 1)

open(DST, 'w').write(src)
print('WROTE', DST, 'lines', len(src.splitlines()))
