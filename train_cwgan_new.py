# -*- coding: utf-8 -*-
"""
Created on Wed Mar  8 10:14:57 2023 and Modifed on Dec 22 20226

@author: seongjoon kang

Training of the conditional WGAN-GP channel generator.

Train/held-out split (by --num_bins N and --split_ratio p, over the 2D distance)
-------------------------------------------------------------------------------
N = 1 : stratified random. The 2D distances are cut into 32 equal-mass bins
        (strata) and a random p-fraction of every stratum is used for training
        (fixed by --seed). Only the amount of training data changes with p; the
        distance distribution stays that of the full data set.
N > 1 : quantile. The 2D distances are cut into N equal-mass bins and the lower
        p-fraction of every bin (in distance order) is used for training.
All RX heights are split together (they share the same 2D positions).

Only the indices are saved (save_model/data_train_test/{tag}_seed{seed}.npz,
tag = strat32_p{p} or dist2D_N{N}_p{p}); the checkpoint stores the file path
('split_file'), and the evaluation script restores the held-out data with them.
With --load_model, the saved indices are read back (not recomputed or saved again),
so that the resumed training uses exactly the same train/held-out data.
"""
import torch
import torch.optim as optim
import torchvision
import subprocess, sys
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from c_wgan import Generator, Critic, initialize_weight, upsample
from utill import gradient_penalty, Dataset
import numpy as np
import pickle
import os
import hashlib
from Herald_square_data.download_data import download_data
import argparse
import time
from datetime import datetime
init_run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
print(f'############### run name : {init_run_name} ###############')

# ------------------------------------------------------------------
# Command-line arguments
# ------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--load_model", action="store_true")
parser.add_argument("--num_bins", type=int, default=16,
                    help="number of equal-mass bins N over the 2D distance range; "
                         "N = 1 gives a stratified random split, N > 1 the quantile split")
parser.add_argument("--batch_size", type=int, default=256, help="Batch size for training model")
parser.add_argument("--n_epoch", type=int, default=100,
                    help="Number of epochs for training model")
parser.add_argument("--lr_g", type=float, default=1e-4,
                    help="Learning rate of generator for training model")
parser.add_argument("--lr_c", type=float, default=1e-4,
                    help="Learning rate of critic for training model")
parser.add_argument("--split_ratio", type=float, default=1.0,
                    help="fraction p of the data used for training (0 < p <= 1); "
                         "N = 1: a random p-fraction of every stratum, N > 1: the lower p-fraction of every bin")
parser.add_argument("--run_name", type=str, default=None,
                    help="name for this run (used in log dir and checkpoint); auto-generated if not given")
parser.add_argument("--seed", type=int, default=999,
                    help="random seed for reproducibility (numpy + torch) and for the stratified random split")
parser.add_argument("--num_workers", type=int, default=4, help="number of DataLoader worker processes")
parser.add_argument("--start_epochs", type=int, default=0, help="epoch of the checkpoint to continue training from")
parser.add_argument("--enable_tensorboard", action="store_true", help="record the logs to show them in tensorboard")
parser.add_argument("--disable_test_train_split", action="store_true",
                    help="if set, the data is not split into training and held-out data")

args = parser.parse_args()

is_load = args.load_model
N_bins = args.num_bins
p_split = args.split_ratio
batch_size = args.batch_size
lr_g = args.lr_g
lr_c = args.lr_c
n_epoch = args.n_epoch
start_epochs = args.start_epochs
enable_tensorboard = args.enable_tensorboard
disable_test_train_split = args.disable_test_train_split
N_STRATA = 32    # N = 1 only: number of strata of the stratified random split (fixed)

assert N_bins >= 1, "num_bins must be at least 1"
# tag in the checkpoint and split-file names; it also tells the two split types apart
split_tag = f"strat{N_STRATA}_p{p_split}" if N_bins == 1 else f"dist2D_N{N_bins}_p{p_split}"

if args.run_name is not None:
    run_name = args.run_name
else:
    run_name = f"{split_tag}_" + datetime.now().strftime("%Y%m%d-%H%M%S") + '_ebin'

assert 0.0 < p_split <= 1.0, "split_ratio must be in (0, 1]"
print(f'loading the saved model is {is_load}')
print(f'split: {split_tag} (N = {N_bins}, p = {p_split})')

# ----------------------------- Reproducibility -----------------------------
if args.seed is not None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f'random seed fixed to {args.seed}')

device = "cuda" if torch.cuda.is_available() else "cpu"
# Input sizes are fixed -> let cuDNN autotune the fastest conv algorithms.
torch.backends.cudnn.benchmark = True

# ------------------------------------------------------------------
# Model hyperparameters
# ------------------------------------------------------------------
img_channel = 3
vertical_repeats = 8          # each parameter row is repeated 8 times in the image
horizontal_repeats = 2        # each path column is repeated 2 times in the image

z_dim = 25
critic_features = 32 + 5
generator_features = 32
critic_iteration = 5          # critic updates per generator update
lambda_gp = 5                 # gradient-penalty weight

print(f'LR of critic: {lr_c}, LR of generator:{lr_g}')
print(f'image channel={img_channel},  Batch size = {batch_size}, the device is {device}, n_epoch={n_epoch}')

data_dir = 'Herald_square_data'

if start_epochs == 0:
    saved_loc = f'save_model/N{N_bins}_p{p_split}/cwgan_z_{z_dim}_{split_tag}_ebin.pt'
else:
    saved_loc = f'save_model/N{N_bins}_p{p_split}/cwgan_z_{z_dim}_{split_tag}_{start_epochs}_ebin.pt'

os.makedirs('save_model', exist_ok=True)
file_path = f'{data_dir}/data_total.pickle'

if os.path.isfile(file_path) is False:
    download_data(pre_processed_only=True)

# ------------------------------------------------------------------
# Load the measured data
#   dataset_0   : (n_samples, 8, 25) channel parameters
#   cond_data_0 : (n_samples, 2) conditions [2D distance (m), RX height (m)]
# ------------------------------------------------------------------
with open(file_path, 'rb') as f:
    dataset_0 = pickle.load(f)

img_size = [dataset_0.shape[-2] * vertical_repeats,
            dataset_0.shape[-1] * horizontal_repeats]

with open(f'{data_dir}/cond_total.pickle', 'rb') as f:
    cond_data_0 = pickle.load(f)

print(f'shape of uploaded condition and training data = {cond_data_0.shape} and {dataset_0.shape}')

# normalized generator conditions: 2D distance / 1 km, height / 120 m, 3D distance / 1 km, angle / 90 deg
dist3d = np.sqrt(cond_data_0[:, 0]**2 + cond_data_0[:, 1]**2)
ang = np.rad2deg(np.arccos(cond_data_0[:, 1] / dist3d))
cond = np.column_stack((cond_data_0[:, 0] / 1000, cond_data_0[:, 1] / 120, dist3d[:, None] / 1000, ang / 90))
cond_vec = torch.tensor(cond)
dataset = torch.tensor(dataset_0[:, None])

d_min, d_max = 0, 0
bin_edges = np.array([8, 1000])
split_file = None

if disable_test_train_split is False:
    dist2d = cond_data_0[:, 0]
    M = len(dist2d)
    d_min, d_max = dist2d.min(), dist2d.max()

    split_dir = 'save_model/data_train_test'
    split_file = f'{split_dir}/{split_tag}_seed{args.seed}.npz'
    # data_hash identifies the data set (same samples in the same order)
    data_hash = hashlib.sha256(np.ascontiguousarray(cond_data_0, dtype=np.float64).tobytes()).hexdigest()

    # normalized rank u = rank/M in [0, 1): equal-mass bins in distance
    # are equal-width bins in u
    order = np.argsort(dist2d, kind='stable')
    u = np.empty(M)
    u[order] = np.arange(M) / M

    if is_load:
        # ---- resumed training: read the saved split instead of making a new one ----
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f'--load_model: split file {split_file} not found')
        with np.load(split_file) as sp:
            if str(sp['data_hash']) != data_hash:
                raise ValueError(f'{split_file} was made for a different (or reordered) data set')
            I = np.zeros(M, dtype=bool)
            I[sp['train_idx']] = True                       # train index -> training samples
        n_b = N_STRATA if N_bins == 1 else N_bins
        bin_edges = np.quantile(dist2d, np.linspace(0.0, 1.0, n_b + 1))   # for logging / checkpoint
        print(f'### train/held-out split read from {split_file}')
    elif N_bins == 1:
        # ---- stratified random split: in each of the 32 strata, draw
        #      round(p * stratum size) training samples at random (seeded) ----
        rng = np.random.default_rng(args.seed)
        stratum = np.floor(u * N_STRATA).astype(int)        # 0 ... N_STRATA-1
        I = np.zeros(M, dtype=bool)
        for b in range(N_STRATA):
            idx_b = np.where(stratum == b)[0]
            I[rng.choice(idx_b, size=int(round(p_split * len(idx_b))), replace=False)] = True
        bin_edges = np.quantile(dist2d, np.linspace(0.0, 1.0, N_STRATA + 1))
    else:
        # ---- quantile split: in each of the N equal-mass bins, the lower
        #      p-fraction of the samples is used for training (deterministic) ----
        rho = u * N_bins - np.floor(u * N_bins)             # position inside the bin, in [0, 1)
        I = (rho < p_split)
        bin_edges = np.quantile(dist2d, np.linspace(0.0, 1.0, N_bins + 1))
    print(f'### bin edges [m]: {np.round(bin_edges, 1)}')
    print(f'### 2D distance range = [{d_min:.1f}, {d_max:.1f}] m')
    print(f'### training samples: {I.sum()} / {M} ({100 * I.sum() / M:.1f}%)')

    # ---- new training only: save the split as indices (the evaluation and a
    #      later --load_model restore the data with them) ----
    if not is_load:
        os.makedirs(split_dir, exist_ok=True)
        np.savez_compressed(split_file,
                            train_idx=np.where(I)[0].astype(np.int32),
                            test_idx=np.where(~I)[0].astype(np.int32),
                            data_hash=data_hash)
        print(f'### train/held-out split saved to {split_file}')

    cond_vec_heldout = cond_vec[~I]
    cond_vec = cond_vec[I]

    dataset_heldout = dataset[~I]
    dataset = dataset[I]

print(f'### shape of conditions and data after splitting are {cond_vec.shape} and {dataset.shape}')
n_cond = cond_vec.shape[1]  # the number of conditions

# ---- the whole training set is kept on the GPU (it is small), and mini-batches
#      are drawn by indexing a random permutation: no DataLoader workers, no
#      pinned memory and no CPU -> GPU copy per batch ----
X_train = dataset.to(device, dtype=torch.float)       # (n_train, 1, 8, 25)
C_train = cond_vec.to(device, dtype=torch.float)      # (n_train, n_cond)
n_train = X_train.shape[0]
n_batches = int(np.ceil(n_train / batch_size))        # last batch may be smaller (as drop_last=False)
print(f'### training data on {device}: {n_train} samples, {n_batches} batches per epoch')

# ------------------------------------------------------------------
# Generator, critic, optimizers
# ------------------------------------------------------------------
gen = Generator(z_dim, img_channel, generator_features, n_cond=n_cond).to(device)
critic = Critic(img_channel, critic_features, img_size=img_size, n_cond=n_cond).to(device)

print("Num params of generator: ", sum(p.numel() for p in gen.parameters()))
print("Num params of critic: ", sum(p.numel() for p in critic.parameters()))

opt_gen = optim.Adam(gen.parameters(), lr=lr_g, betas=(0.5, 0.9))
opt_critic = optim.Adam(critic.parameters(), lr=lr_c, betas=(0.5, 0.9))
# schedulers are optional
scheduler1 = ExponentialLR(opt_gen, gamma=0.999)
scheduler2 = ExponentialLR(opt_critic, gamma=0.999)

# ---- Default values (used when no checkpoint exists or keys are missing) ----
loss_gen_list, loss_critic_list = [], []
ws_dist_list = []
ws_dist_test_list = []
corr_dist_test_list = []
best_test_loss = 100
step = 0
epoch_saved = 0

if is_load == True:
    PATH = saved_loc
    check_points = torch.load(PATH, weights_only=False)

    # ---- Required keys: fail immediately if missing, since resuming
    #      training without model weights is meaningless ----
    gen.load_state_dict(check_points['gen'])
    critic.load_state_dict(check_points['critic'])

    # ---- Optimizer/scheduler states: load if present, otherwise start fresh ----
    if 'opt_gen' in check_points:
        opt_gen.load_state_dict(check_points['opt_gen'])
    else:
        print('!!! opt_gen state not found; optimizer starts fresh')

    if 'opt_critic' in check_points:
        opt_critic.load_state_dict(check_points['opt_critic'])
    else:
        print('!!! opt_critic state not found; optimizer starts fresh')

    if 'scheduler_gen' in check_points:
        scheduler1.load_state_dict(check_points['scheduler_gen'])
    if 'scheduler_critic' in check_points:
        scheduler2.load_state_dict(check_points['scheduler_critic'])

    # ---- Optional keys: keep the defaults defined above if missing ----
    loss_gen_list       = check_points.get('loss_gen', loss_gen_list)
    loss_critic_list    = check_points.get('loss_critic', loss_critic_list)
    ws_dist_list        = check_points.get('ws_dist', ws_dist_list)
    ws_dist_test_list   = check_points.get('ws_dist_test', ws_dist_test_list)
    corr_dist_test_list = check_points.get('corr_dist_test', corr_dist_test_list)
    best_test_loss      = check_points.get('best_test_loss', best_test_loss)
    epoch_saved         = check_points.get('epoch', epoch_saved)
    step                = check_points.get('global_step', step)

    # ---- Log which keys were missing from the checkpoint ----
    expected_keys = ['gen', 'critic', 'opt_gen', 'opt_critic',
                     'scheduler_gen', 'scheduler_critic',
                     'loss_gen', 'loss_critic', 'ws_dist',
                     'ws_dist_test', 'corr_dist_test',
                     'best_test_loss', 'epoch', 'global_step']
    missing = [k for k in expected_keys if k not in check_points]
    if missing:
        print(f'!!! missing keys in checkpoint (defaults used): {missing}')

    print('-----------------------------------------------------')
    print(f'################### the saved model is loaded from {PATH}, previous best loss:{best_test_loss} ##################')
    print('------------------------------------------------------')
    best_test_loss = 0.205
else:
    # Weight initialization must run ONLY when training from scratch;
    # otherwise it would overwrite the loaded checkpoint weights.
    initialize_weight(gen)
    initialize_weight(critic)

# for tensorboard plotting
if enable_tensorboard:
    writer_real = SummaryWriter(f"logs/{run_name}/real")
    writer_fake = SummaryWriter(f"logs/{run_name}/fake")
    writer_loss = SummaryWriter(f"logs/{run_name}/loss")

#print(f"************************************* New model is saved: best loss ={np.round(best_test_loss, 4)} ***************************************")
#saved_loc = f'save_model/cwgan_z_{z_dim}_{split_tag}_{0}_ebin.pt'
#torch.save({
#    'gen': gen.state_dict(),
#    'critic': critic.state_dict(),
#    'opt_gen': opt_gen.state_dict(),
#    'opt_critic': opt_critic.state_dict(),
#    'scheduler_gen': scheduler1.state_dict(),
#    'scheduler_critic': scheduler2.state_dict(),
#}, saved_loc)

# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------
mean_loss = 20
for epoch in range(epoch_saved + 1, n_epoch):
    t_epoch = time.time()                                  # wall-clock time of this epoch

    _ws_test_list, _corr_test_list = [], []
    # per-batch losses are kept as GPU tensors and copied to the CPU once per epoch,
    # so that no .item() call forces a GPU synchronisation in every batch
    _loss_gen_ep, _loss_critic_ep, _w_dist_ep = [], [], []

    perm = torch.randperm(n_train, device=device)          # new shuffle every epoch
    for batch_idx in range(n_batches):
        gen.train()
        critic.train()
        idx = perm[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        cond = C_train[idx]
        real = upsample(X_train[idx], vertical_repeats=8, horizontal_repeats=2, img_channel=3)

        batch_size_now = real.shape[0]
        # Train Critic: max E[critic(real)] - E[critic(fake)]
        for _ in range(critic_iteration):
            noise = torch.randn(batch_size_now, z_dim, 1, 1).to(device)
            fake = gen(noise, cond)

            critic_real = critic(real, cond).reshape(-1)
            critic_fake = critic(fake, cond).reshape(-1)

            gp = gradient_penalty(critic, real, fake, cond, device=device)
            loss_critic = (-(torch.mean(critic_real) - torch.mean(critic_fake))
                           + lambda_gp * gp)

            opt_critic.zero_grad()
            loss_critic.backward(retain_graph=True)
            opt_critic.step()

        w_dist = -(torch.mean(critic_real) - torch.mean(critic_fake))
        # Train Generator: max E[critic(gen_fake)] <-> min -E[critic(gen_fake)]
        gen_fake = critic(fake, cond).reshape(-1)
        loss_gen = -torch.mean(gen_fake)
        opt_gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

        _loss_gen_ep.append(loss_gen.detach())
        _loss_critic_ep.append(loss_critic.detach())
        _w_dist_ep.append(w_dist.detach())

        if batch_idx % 100 == 0 and batch_idx > 0:
            gen.eval()
            critic.eval()
            lr_gen = round(opt_gen.param_groups[0]["lr"], 5)
            lr_critic = round(opt_critic.param_groups[0]["lr"], 5)

            print(f"Epoch [{epoch}/{n_epoch}] Batch {batch_idx}/{n_batches} \
                  Loss D: {loss_critic:.4f}, loss G: {loss_gen:.4f}, LR_G:{lr_gen}, LR_D:{lr_critic}")

            with torch.no_grad():
                # in-training evaluation is disabled; checkpoints are ranked after training
                w_dist_test, corr_dist_test = np.array([0]), np.array([0])
                _ws_test_list.append(w_dist_test.item())
                _corr_test_list.append(corr_dist_test.item())

                #print(f'### WS-distance from TEST is {round(w_dist_test.item(), 5)}, ### corr-distance is {round(corr_dist_test.item(), 5)}')
                ws_dist_test_list.append(w_dist_test.item())
                corr_dist_test_list.append(corr_dist_test.item())

                if enable_tensorboard:
                    img_grid_real = torchvision.utils.make_grid(real[:32, 1:2, :, :], normalize=True)
                    img_grid_fake = torchvision.utils.make_grid(fake[:32, 1:2, :, :], normalize=True)

                    writer_loss.add_scalar("Critic Loss", np.abs(loss_critic.item()), global_step=step)
                    writer_loss.add_scalar("Generator Loss", loss_gen.item(), global_step=step)
                    writer_loss.add_scalar("Wasserstein distance", (critic_real.mean() - critic_fake.mean()).item(), global_step=step)
                    writer_loss.add_scalar("Correlation distance", corr_dist_test.item(), global_step=step)
                    writer_loss.add_scalar("Wasserstein distance for Test", w_dist_test.item(), global_step=step)
                    writer_loss.add_scalar('epoch', epoch, global_step=step)
                    writer_real.add_image("Real", img_grid_real, global_step=step)
                    writer_fake.add_image("Fake", img_grid_fake, global_step=step)
                    writer_loss.flush()
                    step += 1

    # ---- copy this epoch's per-batch losses to the CPU once (one synchronisation) ----
    ep_loss_gen = torch.stack(_loss_gen_ep).cpu().tolist()
    ep_loss_critic = torch.stack(_loss_critic_ep).cpu().tolist()
    ep_w_dist = torch.stack(_w_dist_ep).cpu().tolist()
    loss_gen_list.extend(ep_loss_gen)            # same per-batch lists as before
    loss_critic_list.extend(ep_loss_critic)
    ws_dist_list.extend(ep_w_dist)

    scheduler1.step()
    scheduler2.step()

    avg_gen_loss = np.round(np.mean(ep_loss_gen), 3)
    avg_critic_loss = np.round(np.mean(ep_loss_critic), 3)
    avg_ws_dist = np.round(np.mean(_ws_test_list), 5)
    print(f'--- average LOSS after one epoch: gen:{avg_gen_loss},  critic:{avg_critic_loss}, average W-dist for test data: {avg_ws_dist}')
    print(f'---------- best loss from TEST is {best_test_loss} -------')
    # the .cpu() copy of the losses above waits for the GPU, so this time covers all GPU work
    print(f'---------- epoch {epoch} took {time.time() - t_epoch:.1f} s (training only, without saving) -------')

    mean_loss = np.round(np.mean(_ws_test_list), 6)

    # save a checkpoint at epoch 1 and every epoch from 6 on (exhaustive search;
    # the best checkpoints are selected by the evaluation script after training)
    if epoch >= 1 or epoch == 1:
        if mean_loss < best_test_loss:
            best_test_loss = mean_loss
            print(f"the updated best loss ={np.round(best_test_loss, 4)} ")

        print(f"************************************* New model is saved: best loss ={np.round(best_test_loss, 4)} ***************************************")
        saved_loc = f'save_model/N{N_bins}_p{p_split}/cwgan_z_{z_dim}_{split_tag}_{epoch}_ebin.pt'
        os.makedirs(os.path.dirname(saved_loc), exist_ok=True)   # 2026-12-24: create the folder if missing
        torch.save({
            'gen': gen.state_dict(),
            'critic': critic.state_dict(),
            'opt_gen': opt_gen.state_dict(),
            'opt_critic': opt_critic.state_dict(),
            'scheduler_gen': scheduler1.state_dict(),
            'scheduler_critic': scheduler2.state_dict(),
            'epoch': epoch,
            'best_test_loss': best_test_loss,
            'loss_critic': loss_critic_list,
            'loss_gen': loss_gen_list,
            'ws_dist': ws_dist_list,
            'ws_dist_test': ws_dist_test_list,
            'corr_dist_test': corr_dist_test_list,
            # ---- train/held-out split metadata ----
            'd_min': float(d_min),
            'd_max': float(d_max),
            'bin_edges': np.asarray(bin_edges).tolist(),
            'split_file': split_file,       # saved train/test indices (None if no split)
            'N_bins': N_bins,
            'p_split': p_split,
            'global_step': step,
        }, saved_loc)

if enable_tensorboard:
    writer_loss.close()
    writer_real.close()
    writer_fake.close()

# ----------------------- Automatic evaluation after training -----------------------
# The evaluation finds this run's checkpoints by N and p and uses their 'split_file'.
#eval_cmd = [
#    sys.executable, "EM_distance_eval_v2.py",
#    "--seed", "300", "10", "900",
#    "--n_epoch", "0",                  # used only when --is_all is not given
#    "--split_ratio", str(p_split),
#    "--num_bins", str(N_bins),          # 1 for the stratified random split (pooled evaluation)
#    "--is_all",
#]
print("=" * 60)
print("Training finished. Starting evaluation:")
#print(" ".join(eval_cmd))
print("=" * 60)

del gen, critic
torch.cuda.empty_cache()


eval_cmd = [
    sys.executable, "EM_distance_eval_sameSize_new.py",
    "--seed", "300",
    "--n_epoch", "0",                  # used only when --is_all is not given
    "--split_ratio", str(p_split),
    "--num_bins", str(N_bins),          # 1 for the stratified random split (pooled evaluation)
    "--is_all",
]
print("=" * 60)
print(" ".join(eval_cmd))
print("=" * 60)

result = subprocess.run(eval_cmd)


eval_cmd = [
    sys.executable, "EM_distance_eval_sameSize_new.py",
    "--seed", "330",
    "--n_epoch", "0",                  # used only when --is_all is not given
    "--split_ratio", str(p_split),
    "--num_bins", str(N_bins),          # 1 for the stratified random split (pooled evaluation)
    "--is_all",
]
print("=" * 60)
print(" ".join(eval_cmd))
print("=" * 60)

result = subprocess.run(eval_cmd)
'''
eval_cmd = [
    sys.executable, "EM_distance_eval_sameSize.py",
    "--seed", "900",
    "--n_epoch", "0",                  # used only when --is_all is not given
    "--split_ratio", str(p_split),
    "--num_bins", str(N_bins),          # 1 for the stratified random split (pooled evaluation)
    "--is_all",
]
print("=" * 60)
print(" ".join(eval_cmd))
print("=" * 60)
result = subprocess.run(eval_cmd)
#if result.returncode != 0:
#    print(f"### Evaluation failed with return code {result.returncode}")
#else:
#    print("### Evaluation completed successfully.")
'''
#Displaying train_cwgan_ebin_new.py.
