# per-feature EM: one 1-D EM distance per feature (n x 25 values each), then averaged over the 7 features (as in v2, NOT pooled over features); every EM on batch_size random held-out samples, averaged over n_rep draws
# FIXED evaluation set (N >= 2): every model of the same N is evaluated on the same upper (1 - eval_p) part of each bin (--eval_p, default 0.75 -> upper 25 %), whatever its training p
# DISTANCE CAP (--d_max, off by default; e.g. --d_max 800): only held-out links with 2D distance < d_max are evaluated, for every N, p and the N = 1 reference (the links beyond are too sparse)
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 22 2026

@author: seongjoon kang

Evaluation of trained conditional WGAN-GP channel generators on held-out
2D-distance conditions.

Data split
----------
N = 1 : the split is random, so the held-out samples are read from the test
        indices saved by the training script (the checkpoint's 'split_file').
N > 1 : the split is deterministic (quantile split), so it is recomputed here
        exactly as in training: over all RX heights, the samples are ranked by
        2D distance and cut into N equal-mass bins; rho in [0, 1) is the position
        of a sample inside its bin. Training used rho < p.
        Evaluation set (fixed, --eval_p): rho >= eval_p, i.e. the upper
        (1 - eval_p)-fraction of every bin (default eval_p = 0.75: upper 25 %).
        Since {rho >= 0.75} is inside {rho >= p} for every p <= 0.75, the models
        with p = 0.25, 0.5 and 0.75 of the same N are all evaluated on exactly the
        same held-out samples, none of which they saw in training. The script
        stops if eval_p < p (the set would contain training samples).
        This holds only within one N: different N have different bins.
        All N bins are combined (mean, or median with --bin_median) into the checkpoint EM. Note: the evaluation part of
        the last bin (the farthest 2D distances) has no training data beyond it, so
        it is extrapolation; the other bins are interpolation.
With p = 1.0 nothing is held out, so all samples are used (eval_p is not applied).
N = 1 : eval_p is not applied (random split; the saved test indices are used).

Distance cap (--d_max, off by default; e.g. --d_max 800)
--------------------------------------------------------
The links are not uniformly distributed over the 2D distance: beyond about 800 m the
link density drops sharply (about 3.8 % of all links lie there). Only held-out links
with 2D distance < d_max are evaluated, for every N, every p and the N = 1 reference,
so that all EM distances refer to the same distance range. A bin whose evaluation part
lies entirely beyond d_max (e.g. the last bin for N = 8 and 16) has no evaluation
samples and is left out of the average. The cap is off by default (--d_max 0);
--bin_median always switches it off.

Checkpoints: save_model/cwgan_z_25_{tag}_*_ebin.pt, with the same tag as in training
  N = 1 : strat32_p{p}      (stratified random split)
  N > 1 : dist2D_N{N}_p{p}  (quantile split)

N >= 2: per-bin EM distance (N equal-mass 2D-distance bins per RX height), as before.
N = 1 : the test set always holds --n1_test_frac (default 0.25) of ALL links, whatever p:
        that many links are drawn at random (fixed seed, so the same links for every checkpoint
        and every --seed) from the saved test indices. p = 0.75: all of the held-out links,
        p = 0.5: half of them, p = 0.25: one third. This is the size of the N >= 2 evaluation set.
        By default (--n1_bins 1) there are no distance bins: at each RX height, all links of this
        test set are split at random into groups of about batch_size (1500) links, one EM distance is
        computed per group, and the EM distances of the groups are averaged. All links are used, and
        every EM has the sample size of the N >= 2 bins. This is repeated --n_rep times with a new
        random grouping and new noise, and the n_rep results are averaged.
        --n1_bins n (n > 1) gives the per-bin EM distance with n equal-mass bins instead
        (EM_dist_mean and EM_dist_median: mean / median over the bins).

Metrics
-------
1) EM (Wasserstein-1) distance between generated and measured channel
   parameters, computed separately for each of the 7 parameters (path loss,
   delay, AoD, ZoD, AoA, ZoA, phase): for one parameter, its values on all 25
   paths and all samples form one 1-D sample (n x 25 values), and one 1-D EM
   distance (scipy) is computed. The 7 per-parameter EM distances are averaged
   at the end (together with the seeds and heights).
   Two modes (--em_mode):
     pooled  : all held-out samples of a height are pooled (previous behavior)
     per_bin : the EM distance is computed separately in each 2D-distance bin,
               using only the held-out samples of that bin, and then averaged
               over the bins (with --bin_median: the median over the bins is
               taken instead of the mean, for each parameter; applied to N = 1
               per-bin evaluation as well; the distance cap is then switched off,
               so all bins including the last one are used)
2) Correlation-matrix distance (CMD) between the 200 x 200 correlation
   matrices of the generated and measured data (8 paths x 25 values).

Equal evaluation sample size
----------------------------
Every EM distance is computed on the same number of
samples: n_eval = batch_size measured held-out samples drawn at random WITHOUT
replacement (and one generated sample per drawn condition). This is repeated n_rep
times with new draws, and the n_rep EM distances are averaged. Since the empirical
EM distance is biased upward for small samples, this removes the sample-size effect
from comparisons across N, p and the N = 1 reference. A bin with fewer than n_eval
held-out samples is evaluated on all of them, with a warning (its bias is then larger).

Outputs
-------
(all names end in _perfeat, so that the _allfeat results of the pooled-feature version are not overwritten)
- save_model/ws_dist/EM_dist_{N}_p_{p}[_perbin]_perfeat[_n1bins{n}][_test{frac}_rep{n_rep}][_eval{eval_p}][_dmax{d_max}][_binmedian]_seed_{seed}.csv : EM distance per checkpoint
  columns: epoch, EM_dist (the main value: mean over the bins, or median with --bin_median; rows sorted by it),
  and EM_dist_mean and EM_dist_median (both combinations of the same per-bin values; in pooled mode,
  e.g. N = 1, both equal EM_dist)
  (_eval{eval_p} is added for N >= 2 and p < 1, _n1bins{n} for N = 1 evaluated per bin, and _dmax{d_max}
   when the distance cap is on, _binmedian with --bin_median, so that earlier results are not overwritten)
- save_model/ws_dist/corr_dist_{N}_p_{p}[_perbin]_perfeat.csv  : average CMD per checkpoint (saving disabled)
- only with --save_bins (per_bin mode), for all evaluated checkpoints ({suffix} as in the EM_dist file):
    save_model/ws_dist/EM_per_bin_{N}_p_{p}{suffix}_seed_{seed}.csv
      one row per (checkpoint, bin), averaged over the seeds and heights; columns: epoch,
      ckpt_EM (the checkpoint's overall EM, as in the EM_dist file), bin, u_lo, u_hi (bin range in the 2D-distance
      quantile), n_eval (evaluated samples per height, mean over heights), the 7
      per-parameter EM distances and their mean
    save_model/ws_dist/EM_per_bin_detail_{N}_p_{p}{suffix}_seed_{seed}.csv
      the same per (checkpoint, seed, height, bin), with the 2D-distance range of the
      bin at that height (d_lo, d_hi, in m); skipped bins have NaN EM values
- EM values are not rounded (they were rounded to 5 decimals before).
- With --batch_size other than 1500, _bs{n} is added before _seed in every output file name.
- Checkpoints are NOT deleted (the cleanup with os.remove is disabled): every seed and every eval_p
  then sees the same checkpoints.

Note
----
The EM distance has a finite-sample bias of roughly O(1/sqrt(n)). Since a bin
contains only about (1 - p)/N of the held-out samples, per-bin values are
systematically larger than pooled values. Compare per-bin results only across
checkpoints with the same (N_bins, split_ratio).
"""
import torch
# make cuDNN deterministic so that repeated evaluations give identical results
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import numpy as np
import pickle
import os
import hashlib
from scipy.stats import wasserstein_distance as w_dist
from c_wgan import Generator
import argparse
import glob
import pandas as pd
import time

# ------------------------------------------------------------------
# Command-line arguments
# ------------------------------------------------------------------
parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int, nargs='+', default=[333],
                    help="random seed(s); results are averaged over all given seeds")
parser.add_argument("--path", type=str, default='save_model/cwgan_z_25_6_24_ch3.pt',
                    help='path to load the saved model')
parser.add_argument("--num_bins", type=int, default=16,
                    help="number of equal-mass bins N over the 2D distance range")
parser.add_argument("--split_ratio", type=float, default=0.5,
                    help="fraction p of each bin allocated to training (0 < p <= 1); "
                         "the lower p-fraction of every bin is used for training, the rest is held out")
parser.add_argument("--n_epoch", type=int, default=0,
                    help="epoch of the checkpoint to evaluate (0: checkpoint without epoch tag)")
parser.add_argument("--n_keep", type=int, default=15,
                    help="number of best checkpoints (lowest EM distance) to keep with --is_all")
parser.add_argument("--em_mode", type=str, default='per_bin', choices=['per_bin', 'pooled'],
                    help="per_bin: EM distance per 2D-distance bin, then averaged over bins; "
                         "pooled: EM distance over all held-out samples (previous behavior)")
parser.add_argument("--batch_size", type=int, default=1500,
                    help="n_eval: number of held-out samples drawn for every EM distance (per bin, or per "
                         "height when pooled), also the generator chunk size (default 1500); a value other "
                         "than 1500 adds _bs{n} to the output file names")
parser.add_argument("--n_rep", type=int, default=1,
                    help="number of random draws of n_eval = batch_size held-out samples; "
                         "the EM distance is computed per draw and averaged over the draws")
parser.add_argument("--eval_p", type=float, default=0.75,
                    help="N >= 2: evaluate on the fixed set rho >= eval_p of every bin "
                         "(default 0.75: upper 25 %%), for every training p <= eval_p")
parser.add_argument("--d_max", type=float, default=0.0,
                    help="evaluate only held-out links with 2D distance < d_max (m), for every N and p "
                         "and for N = 1, e.g. --d_max 800; default 0: no cap")
parser.add_argument("--n1_bins", type=int, default=1,
                    help="N = 1: 1 (default) gives the pooled EM distance without distance bins; "
                         "n > 1 gives the per-bin EM distance with n equal-mass bins")
parser.add_argument("--n1_test_frac", type=float, default=0.25,
                    help="N = 1: size of the test set as a fraction of ALL links (default 0.25), drawn at "
                         "random from the saved held-out links, so that it is the same for every p; "
                         "0 uses all held-out links and batch_size draws (previous behavior)")
parser.add_argument("--bin_median", action="store_true",
                    help="per_bin mode: combine the per-bin EM distances by the median over the bins "
                         "(for each parameter) instead of the mean; switches the distance cap off "
                         "(--d_max is ignored), so all bins including the last one are used; off by default")
parser.add_argument("--save_bins", action="store_true",
                    help="per_bin mode: also save the per-bin EM files (EM_per_bin_*); "
                         "without it only the EM per checkpoint (EM_dist_*) is saved")
parser.add_argument("--min_bin_samples", type=int, default=20,
                    help="per_bin: bins with fewer held-out samples are skipped")
parser.add_argument("--verbose", action="store_true", help="print detailed results")
parser.add_argument("--is_all", action="store_true",
                    help="evaluate all saved checkpoints of (N, p) and delete all but the n_keep best")

args = parser.parse_args()
split_ratio = args.split_ratio
N_bins = args.num_bins
seed_list = args.seed
PATH = args.path
n_epoch = args.n_epoch
verbose = args.verbose
is_all = args.is_all
em_mode = args.em_mode
d_max = args.d_max
if args.bin_median:
    # the median over the bins already limits the influence of a single outlying bin, so the
    # distance cap is switched off and all bins, including the last one, are evaluated
    d_max = 0.0
# bins used for the per-bin EM: N for the quantile split; for N = 1 (random split) the
# test links are grouped into n1_bins equal-mass bins, as for the reference used so far
n_bins_eval = N_bins if N_bins > 1 else args.n1_bins
if N_bins == 1 and args.n1_bins <= 1 and em_mode == 'per_bin':
    print('N = 1: pooled EM distance (no distance bins)')
    em_mode = 'pooled'
if N_bins == 1 and em_mode == 'per_bin':
    print(f'N = 1: per-bin EM distance with {n_bins_eval} equal-mass bins')
if d_max > 0:
    print(f'distance cap: only held-out links with 2D distance < {d_max:g} m are evaluated')
if args.bin_median and em_mode == 'per_bin':
    print('bins combined by the median (per parameter) instead of the mean; distance cap off (all bins evaluated)')
# N = 1 only: fixed-size test set (n1_test_frac of all links); without bins all of it is used
n1_test_frac = args.n1_test_frac
if not 0 <= n1_test_frac <= 1:
    raise ValueError(f'--n1_test_frac must be in [0, 1], got {n1_test_frac}')
use_n1_frac = (N_bins == 1) and (split_ratio < 1.0) and (n1_test_frac > 0)
N_STRATA = 32            # strata of the random split in the training script
N1_TEST_SEED = 12345     # fixed: the same test links for every checkpoint and every --seed
n_rep = args.n_rep
min_bin_samples = args.min_bin_samples
eval_p = args.eval_p
# the fixed evaluation set is applied only to the quantile split (N >= 2) with p < 1
use_eval_p = (N_bins > 1) and (split_ratio < 1.0)
if use_eval_p and eval_p < split_ratio:
    # rho in [eval_p, p) was used for training, so it must not be evaluated
    raise ValueError(f'eval_p = {eval_p} < split_ratio = {split_ratio}: the evaluation set '
                     f'would contain training samples; use eval_p >= split_ratio')
if use_eval_p:
    print(f'fixed evaluation set: rho >= {eval_p} in each of the {N_bins} bins '
          f'(upper {100 * (1 - eval_p):.0f} %), training p = {split_ratio}')

# ------------------------------------------------------------------
# Model hyperparameters (must match the ones used for training)
# ------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'the device is {device}, N_bins = {N_bins}, split_ratio={split_ratio}, em_mode={em_mode}')

z_dim = 25                    # dimension of the latent noise vector
img_channel = 3               # number of channels of the generated channel image
critic_features = 32 + 5      # not used here; kept for consistency with training
generator_features = 32       # base number of generator feature maps
batch_size = args.batch_size  # n_eval per EM distance, and maximum samples per generator forward pass (--batch_size)
n_cond = 4                    # number of conditions: 2D distance, height, 3D distance, angle
print(f'******************** n_rep  =  {n_rep}, batchsize = {batch_size}  ***********')
# ------------------------------------------------------------------
# Checkpoints to evaluate
# ------------------------------------------------------------------
# same tag as in the training script: N = 1 -> stratified random, N > 1 -> quantile
tag = f'strat32_p{split_ratio}' if N_bins == 1 else f'dist2D_N{N_bins}_p{split_ratio}'
if is_all:
    # all epoch-tagged checkpoints of this (N, p)
    model_files = glob.glob(f'save_model_shared/N{N_bins}_p{split_ratio}/cwgan_z_25_{tag}_*_ebin.pt')
elif n_epoch == 0:
    model_files = [f'save_model_shared/N{N_bins}_p{split_ratio}/cwgan_z_25_{tag}_ebin.pt']             # checkpoint without epoch tag
else:
    model_files = [f'save_model_shared/N{N_bins}_p{split_ratio}/cwgan_z_25_{tag}_{n_epoch}_ebin.pt']

print(f'number of model files ={len(model_files)}')
# ------------------------------------------------------------------
# Load the measured data
#   dataset_0   : (n_samples, 8, 25) channel parameters (8 paths x 25 values)
#   cond_data_0 : (n_samples, 2) conditions [2D distance (m), RX height (m)]
# ------------------------------------------------------------------
data_dir = 'Herald_square_data'
os.makedirs('save_model', exist_ok=True)
os.makedirs('save_model/ws_dist', exist_ok=True)
file_path = f'{data_dir}/data_total.pickle'
with open(file_path, 'rb') as f:
    dataset_0 = pickle.load(f)
with open(f'{data_dir}/cond_total.pickle', 'rb') as f:
    cond_data_0 = pickle.load(f)
print(f'shape of uploaded condition data = {cond_data_0.shape}')
print(f'shape of uploaded training data is {dataset_0.shape}')

# order of the 7 parameters along axis 1 of the data, and the names used in the tables
keys = ['path_loss', 'delay', 'zoa', 'aoa', 'zod', 'aod', 'phase']
table_keys = ['path_loss', 'delay', 'aod', 'zod', 'aoa', 'zoa', 'phase']
out_keys = table_keys         # one EM distance per parameter (7 columns)
height_list = [1.6, 30, 60, 90, 120]      # RX heights in the data set (m)

# The generator outputs an image in which each channel parameter is duplicated
# over blocks of pixels. These indices pick one representative pixel per block,
# recovering the original 8 x 25 parameter matrix.
ROW_IDX = np.arange(8) * 8 + 5      # 8 rows (one per parameter group)
COL_IDX = np.arange(25) * 2 + 1     # 25 columns (one per path)


def em_equal_n(gen, cond, dataset, sel, tag=''):
    """EM distance on a fixed number of samples, averaged over n_rep random draws.

    In each of the n_rep draws, n_eval = batch_size held-out samples are drawn at
    random without replacement from sel (indices into cond / dataset of this height),
    one sample is generated per drawn condition, and the 7 per-parameter EM
    distances (em_per_key) are computed. Returns (mean EM over the draws (7,),
    fake and real of the first draw).
    """
    n_eval = min(batch_size, len(sel))
    if len(sel) < batch_size:
        print(f'  warning{tag}: only {len(sel)} held-out samples (< n_eval = {batch_size}); '
              f'all of them are used, so the sample size is smaller than elsewhere')
    em_rep, first = [], None
    for r in range(n_rep):
        idx = sel[np.random.choice(len(sel), n_eval, replace=False)]   # equal sample size
        fake = generate(gen, cond[idx])
        real = dataset[idx]
        em_rep.append(em_per_key(fake, real))
        if first is None:
            first = (fake, real)
    return np.mean(em_rep, axis=0), first[0], first[1]


def em_all_links(gen, cond, dataset, sel, tag=''):
    """N = 1: EM distance over all links in sel, in groups of about batch_size links.

    The links are split at random into groups of about batch_size, one EM distance per
    parameter is computed for each group, and the groups are averaged, so that every EM has
    the same sample size as for the N >= 2 bins. Repeated n_rep times with a new grouping and
    new noise; the results are averaged. Returns the same as em_equal_n.
    """
    n_groups = max(1, int(round(len(sel) / batch_size)))
    em_rep, first = [], None
    for r in range(n_rep):
        idx = np.random.permutation(sel)             # new random grouping
        fake = generate(gen, cond[idx])              # one generated sample per link, new noise
        real = dataset[idx]
        groups = np.array_split(np.arange(len(idx)), n_groups)
        em_rep.append(np.mean([em_per_key(fake[g], real[g]) for g in groups], axis=0))
        if first is None:
            first = (fake, real)
    # spread between the repetitions (mean over the 7 parameters): shows whether n_rep is large enough
    spread = f', SD between repetitions = {np.std(np.mean(em_rep, axis=1), ddof=1):.2e}' if n_rep > 1 else ''
    print(f'  {tag}: {len(sel)} links in {n_groups} groups of about {len(sel) // n_groups}, '
          f'n_rep = {n_rep}, EM = {np.mean(em_rep):.6f}{spread}')
    return np.mean(em_rep, axis=0), first[0], first[1]


@torch.no_grad()
def generate(gen, cond_np):
    """Generate one channel sample per condition row.

    Args:
        gen     : trained generator (in eval mode)
        cond_np : (n, n_cond) array of normalized conditions
    Returns:
        (n, 8, 25) array of generated channel parameters
    """
    out = []
    n_chunks = max(1, int(np.ceil(len(cond_np) / batch_size)))
    # split into chunks of at most batch_size to bound GPU memory
    for idx in np.array_split(np.arange(len(cond_np)), n_chunks):
        noise = torch.randn(len(idx), z_dim, 1, 1, device=device)
        c = torch.as_tensor(cond_np[idx], dtype=torch.float32, device=device)
        img = gen(noise, c)[:, 0].cpu().numpy()                  # first image channel: (n, H, W)
        out.append(img[:, ROW_IDX][:, :, COL_IDX])               # down-sample to (n, 8, 25)
    return np.concatenate(out, axis=0)


def em_per_key(fake, real):
    """EM distance between generated and measured data for each of the 7 parameters.

    Each parameter is treated as a 1-D distribution over all paths and samples:
    fake[:, i] -> n_fake x 25 values, real[:, i] -> n_real x 25 values.
    Returns an array of length 7, in the order of table_keys (averaged later).
    """
    return np.array([w_dist(fake[:, i].reshape(-1), real[:, i].reshape(-1))
                     # 2026-12-24: compute in table_keys order so that values match their names
                     for i in (keys.index(k) for k in table_keys)])     # not rounded


def load_split(ckpt, path_i):
    """Boolean mask of the held-out samples (order of cond_data_0 / dataset_0).
    N = 1: from the saved test indices; N > 1: recomputed (quantile split);
    all True when p = 1.0."""
    M = len(cond_data_0)
    if split_ratio == 1.0:
        return np.ones(M, dtype=bool)           # nothing held out: evaluate on all samples

    if N_bins > 1:
        # ---- quantile split, same computation as in the training script ----
        # rank all samples (all heights together) by 2D distance; u = rank/M in [0, 1)
        dist2d_all = cond_data_0[:, 0]
        order = np.argsort(dist2d_all, kind='stable')
        u = np.empty(M)
        u[order] = np.arange(M) / M
        rho = u * N_bins - np.floor(u * N_bins)     # position inside the bin, in [0, 1)
        train = (rho < split_ratio)                 # training samples (lower p-fraction of every bin)
        # fixed evaluation set: upper (1 - eval_p)-fraction of every bin, the same for every p <= eval_p
        heldout = (rho >= eval_p)
        assert not np.any(heldout & train), 'evaluation set overlaps the training set'
        print(f'quantile split recomputed (N = {N_bins}, p = {split_ratio}): '
              f'{(~train).sum()} held-out samples, of which {heldout.sum()} '
              f'(rho >= {eval_p}) are evaluated')
        return heldout

    # ---- N = 1: random split, read the saved test indices ----
    split_file = ckpt.get('split_file')
    if split_file is None or not os.path.isfile(split_file):
        raise FileNotFoundError(f'{path_i}: split file not found ({split_file})')

    with np.load(split_file) as sp:
        # the indices must refer to this data set (same samples, same order)
        data_hash = hashlib.sha256(np.ascontiguousarray(cond_data_0, dtype=np.float64).tobytes()).hexdigest()
        if str(sp['data_hash']) != data_hash:
            raise ValueError(f'{split_file} was made for a different (or reordered) data set')
        test_idx = sp['test_idx']

    n_all = len(test_idx)
    if use_n1_frac:
        # fixed test-set size for every p: n1_test_frac of ALL links, drawn from the held-out links
        n_test = int(round(n1_test_frac * M))
        if n_test > n_all + N_STRATA:           # more than the rounding of the 32 strata
            raise ValueError(f'n1_test_frac = {n1_test_frac} needs {n_test} links, but only {n_all} are held out '
                             f'(p = {split_ratio}); use n1_test_frac <= {1 - split_ratio:g}')
        if n_test < n_all:
            test_idx = np.random.default_rng(N1_TEST_SEED).choice(test_idx, n_test, replace=False)

    heldout = np.zeros(M, dtype=bool)
    heldout[test_idx] = True                    # test index -> held-out samples
    print(f'test indices read from {split_file}: {n_all} held-out samples, of which {heldout.sum()} '
          f'({100 * heldout.sum() / M:.2f} % of all links) are evaluated')
    return heldout


# results per checkpoint, keyed by epoch
avg_mean_loss_dict, avg_corr_dict = dict(), dict()
em_mean_dict, em_med_dict = dict(), dict()   # per_bin mode: checkpoint EM with the mean / median over the bins
bin_rows = []              # per_bin mode: one row per (checkpoint, seed, height, bin), saved at the end
epoch_to_path = dict()
print(f'model files: {model_files}')
for idx, path_i in enumerate(model_files):
    print(f'file index = {idx}, ######{path_i}######')

    t_start = time.time()
    # ---------------- load the generator ----------------
    gen = Generator(z_dim, img_channel, generator_features, n_cond=n_cond).to(device)
    # load the checkpoint to the CPU: it also holds the critic and both optimizer
    # states, which are not needed here and would otherwise stay on the GPU
    ckpt = torch.load(path_i, weights_only=False, map_location='cpu')   # read the file once
    gen.load_state_dict(ckpt['gen'])                 # copies the weights to the GPU model
    epoch = ckpt['epoch']
    best_loss = ckpt['best_test_loss']
    print(f'===== epoch {epoch} ===== loss: {np.round(best_loss, 5)}')
    gen.eval()

    # held-out samples: saved test indices (N = 1) or recomputed quantile split (N > 1)
    heldout_0 = load_split(ckpt, path_i)
    if d_max > 0:
        n_before = heldout_0.sum()
        heldout_0 = heldout_0 & (cond_data_0[:, 0] < d_max)     # distance cap, the same for every N and p
        print(f'distance cap {d_max:g} m: {heldout_0.sum()} of {n_before} held-out samples are evaluated')
    del ckpt                                         # the rest of the checkpoint is not needed

    wdist_list_h = []          # one row of 7 EM distances (one per parameter) per (seed, height)
    wdist_mean_h, wdist_med_h = [], []   # per_bin mode: the same with the mean and with the median over the bins
    mean_corr_dist = []        # one CMD value per (seed, height)

    for seed_i, seed in enumerate(seed_list):
        print(f'seed: {seed}')
        if verbose:
            print(f' seed = {seed}')
        # fix all random generators so the noise vectors are reproducible
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        for height in height_list:
            # ---------------- data of this RX height ----------------
            I_h = (cond_data_0[:, 1] == height)
            cond_data = cond_data_0[I_h]
            dataset = dataset_0[I_h]
            test_mask = heldout_0[I_h]                      # held-out samples of this height

            # normalized generator conditions:
            #   2D distance / 1 km, height / 120 m, 3D distance / 1 km, angle / 90 deg
            dist3d = np.sqrt(cond_data[:, 0]**2 + cond_data[:, 1]**2)
            ang = np.rad2deg(np.arccos(cond_data[:, 1] / dist3d))     # angle from the vertical
            cond = np.column_stack((cond_data[:, 0] / 1000, cond_data[:, 1] / 120,
                                    dist3d[:, None] / 1000, ang / 90))

            # ---------------- equal-mass bins over the 2D distance (per-bin EM only) ----------------
            # As before: u is the empirical CDF value of each sample's 2D distance within
            # this height, so that floor(u * N) gives N bins with (almost) the same number
            # of samples. Only the grouping into bins is computed here; which samples are
            # held out comes from the saved test indices (test_mask).
            dist2d = cond_data[:, 0]
            M = len(dist2d)
            order = np.argsort(dist2d, kind='stable')
            ranks = np.empty(M, dtype=np.float64)
            ranks[order] = np.arange(M)
            u = ranks / M                                   # empirical CDF value, in [0, 1)
            bin_idx = np.floor(u * n_bins_eval).astype(int) # bin index 0 ... n_bins_eval-1

            if height == 1.6 and seed_i == 0 and verbose:
                bin_edges = np.quantile(dist2d, np.linspace(0.0, 1.0, n_bins_eval + 1))
                print(f'### 2D distance range = [{dist2d.min():.1f}, {dist2d.max():.1f}] m')
                print(f'### quantile bin edges [m]: {np.round(bin_edges, 1)}')
                print(f'### held-out samples: {test_mask.sum()} / {M}, per bin: '
                      f'{np.bincount(bin_idx[test_mask], minlength=n_bins_eval).tolist()}')

            if em_mode == 'per_bin':
                # ---------------- EM distance per bin, then averaged over bins ----------------
                em_bins = np.full((n_bins_eval, len(out_keys)), np.nan)   # NaN marks skipped bins
                fake_pool, real_pool = [], []                    # pooled data for the CMD
                for b in range(n_bins_eval):
                    # held-out samples that fall into bin b
                    sel = np.where(test_mask & (bin_idx == b))[0]
                    # one row per bin for the per-bin output files (EM filled in below)
                    in_bin = dist2d[bin_idx == b]
                    row = dict(epoch=epoch, seed=seed, height=height, bin=b,
                               u_lo=b / n_bins_eval, u_hi=(b + 1) / n_bins_eval,
                               d_lo=in_bin.min(), d_hi=in_bin.max(),
                               n_heldout=len(sel),                        # evaluation samples in this bin
                               n_eval=min(batch_size, len(sel)) if len(sel) >= min_bin_samples else 0)
                    row.update({k: np.nan for k in out_keys})
                    bin_rows.append(row)
                    if len(sel) < min_bin_samples:
                        continue                     # skipped bin: its EM values stay NaN
                    # EM on n_eval = batch_size random held-out samples of this bin,
                    # averaged over n_rep draws (same sample size for every N and p)
                    em_bins[b], fake, real = em_equal_n(gen, cond, dataset, sel,
                                                        tag=f' [h={height}, bin {b}]')
                    row.update(dict(zip(out_keys, em_bins[b])))   # 7 per-parameter EM of this bin
                    # first draw of every bin, pooled for the CMD (one generated per measured)
                    fake_pool.append(fake)
                    real_pool.append(real)

                n_valid = np.sum(~np.isnan(em_bins[:, 0]))
                if n_valid < n_bins_eval:
                    print(f'  [h={height}] {n_bins_eval - n_valid} bin(s) skipped '
                          f'(< {min_bin_samples} held-out samples, e.g. beyond the distance cap)')

                # combine the bins: mean (default, equal weight per evaluated bin, since bins hold the
                # same number of samples) or median (--bin_median), for each parameter;
                # bins without evaluation samples, e.g. beyond the distance cap, are left out (NaN)
                w_mean = np.nanmean(em_bins, axis=0)
                w_med = np.nanmedian(em_bins, axis=0)
                wdist_mean_h.append(w_mean.tolist())
                wdist_med_h.append(w_med.tolist())
                wdist_h = w_med if args.bin_median else w_mean     # main value
                model_data_all = np.concatenate(fake_pool, axis=0)
                origin_data_all = np.concatenate(real_pool, axis=0)
                if verbose:
                    print(f'height = {height}, per-bin EM (mean over params): '
                          f'{np.round(np.nanmean(em_bins, axis=1), 4)}')
            else:
                # ---------------- pooled EM distance ----------------
                sel_all = np.where(test_mask)[0]
                if use_n1_frac:
                    # N = 1: all links of the fixed-size test set at this height
                    wdist_h, model_data_all, origin_data_all = em_all_links(
                        gen, cond, dataset, sel_all, tag=f'h={height}')
                else:
                    # EM on n_eval = batch_size random held-out samples of this height,
                    # averaged over n_rep draws
                    wdist_h, model_data_all, origin_data_all = em_equal_n(
                        gen, cond, dataset, sel_all, tag=f' [h={height}, pooled]')

            # ---------------- correlation-matrix distance (CMD) ----------------
            # CMD = 1 - tr(R_data R_model) / (||R_data||_F ||R_model||_F), in [0, 1];
            # 0 means identical correlation structure. Computed over the pooled held-out samples.
            corr_model = np.corrcoef(model_data_all.reshape(-1, 8 * 25).T)
            corr_data = np.corrcoef(origin_data_all.reshape(-1, 8 * 25).T)
            corr_dist = 1 - np.trace(corr_data.dot(corr_model)) / (
                np.linalg.norm(corr_data, ord='fro') * np.linalg.norm(corr_model, ord='fro'))

            if verbose:
                print(f'height = {height}')
                print(dict(zip(out_keys, np.round(wdist_h, 5).tolist())))

            wdist_list_h.append(wdist_h.tolist())
            mean_corr_dist.append(corr_dist)

    # ---------------- summary of this checkpoint ----------------
    # average over seeds, heights and the 7 parameters
    avg_corr_dict[epoch] = float(np.mean(mean_corr_dist))
    wdist_list_h = np.array(wdist_list_h)
    # 2026-12-24: print one row per RX height (seed average), columns as in the paper table
    em_table = wdist_list_h.reshape(len(seed_list), len(height_list), -1).mean(axis=0)
    print('height & ' + ' & '.join(table_keys))
    for h, row in zip(height_list, em_table):
        print(f'{h} m & ' + ' & '.join(str(v) for v in row) + r' \\')
    print(f'=================================== average EM distance ({em_mode}, epoch={epoch}): {np.round(np.mean(wdist_list_h), 5)}, '
          f'corr-distance: {np.round(np.mean(mean_corr_dist), 5)}')
    avg_mean_loss_dict[epoch] = float(np.mean(wdist_list_h))       # not rounded
    if em_mode == 'per_bin':
        em_mean_dict[epoch] = float(np.mean(wdist_mean_h))          # mean over the bins
        em_med_dict[epoch] = float(np.mean(wdist_med_h))            # median over the bins
    epoch_to_path[epoch] = path_i

    # free this checkpoint's generator before the next one is loaded
    del gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f'  GPU memory after release: {torch.cuda.memory_allocated() / 2**20:.0f} MiB allocated, '
              f'{torch.cuda.memory_reserved() / 2**20:.0f} MiB reserved')
    print(f'  time for this checkpoint: {time.time() - t_start:.1f} s')

# ------------------------------------------------------------------
# Rank checkpoints (ascending: lower distance is better) and save
# ------------------------------------------------------------------
sorted_avg_corr_dict = dict(sorted(avg_corr_dict.items(), key=lambda x: x[1]))
sorted_avg_mean_loss_dict = dict(sorted(avg_mean_loss_dict.items(), key=lambda x: x[1]))

print('-------------Final Result ---------------')
print(f'corr_score: {sorted_avg_corr_dict}')
#print('-----------------------------------------')
print(f'mean loss : {sorted_avg_mean_loss_dict}')
# separate file names per mode so that pooled and per-bin results are not overwritten
suffix = ('' if em_mode == 'pooled' else '_perbin') + '_perfeat'   # per-feature EM results
if N_bins == 1 and em_mode == 'per_bin':
    suffix += f'_n1bins{n_bins_eval}' # N = 1 evaluated per bin
if use_n1_frac:
    suffix += f'_test{n1_test_frac:g}_rep{n_rep}'   # N = 1: fixed-size test set, repetitions
if use_eval_p:
    suffix += f'_eval{eval_p}'        # results on the fixed evaluation set rho >= eval_p
if d_max > 0:
    suffix += f'_dmax{d_max:g}'       # distance cap
if em_mode == 'per_bin' and args.bin_median:
    suffix += '_binmedian'            # median over the bins instead of the mean
if batch_size != 1500:
    suffix += f'_bs{batch_size}'      # non-default evaluation sample size
#pd.DataFrame(sorted_avg_corr_dict.items(), columns=['epoch', 'corr_dist']).to_csv(
#    f'save_model/ws_dist/corr_dist_{N_bins}_p_{split_ratio}{suffix}.csv', index=False)
df_em = pd.DataFrame(sorted_avg_mean_loss_dict.items(), columns=['epoch', 'EM_dist'])
if em_mode == 'per_bin':
    # both combinations of the same per-bin values, so that mean and median can be compared
    df_em['EM_dist_mean'] = df_em['epoch'].map(em_mean_dict)
    df_em['EM_dist_median'] = df_em['epoch'].map(em_med_dict)
else:
    # pooled (e.g. N = 1 on the whole test set): there are no bins, so both columns hold the
    # pooled EM distance; plotting scripts that read EM_dist_mean / EM_dist_median still work
    df_em['EM_dist_mean'] = df_em['EM_dist']
    df_em['EM_dist_median'] = df_em['EM_dist']
df_em.to_csv(f'save_model/ws_dist/EM_dist_{N_bins}_p_{split_ratio}{suffix}_seed_{seed_list[0]}.csv', index=False)

# ------------------------------------------------------------------
# Per-bin EM distances (per_bin mode only)
# ------------------------------------------------------------------
if em_mode == 'per_bin' and bin_rows and args.save_bins:
    df = pd.DataFrame(bin_rows)
    df['mean'] = df[out_keys].mean(axis=1)                    # mean over the 7 parameters
    df.insert(1, 'ckpt_EM', df['epoch'].map(avg_mean_loss_dict))
    base = f'save_model/ws_dist/EM_per_bin_{{}}{N_bins}_p_{split_ratio}{suffix}_seed_{seed_list[0]}.csv'

    # 1) every (checkpoint, seed, height, bin)
    df.to_csv(base.format('detail_'), index=False)

    # 2) averaged over the seeds and heights: one row per (checkpoint, bin),
    #    checkpoints in the same order as the EM_dist file (best first).
    #    A bin skipped at some height is averaged over the heights where it was evaluated.
    df_bin = (df.groupby(['epoch', 'ckpt_EM', 'bin', 'u_lo', 'u_hi'], as_index=False)
                .agg(n_heldout=('n_heldout', 'mean'), n_eval=('n_eval', 'mean'),
                     **{k: (k, 'mean') for k in out_keys}))
    df_bin['mean'] = df_bin[out_keys].mean(axis=1)
    df_bin = df_bin.sort_values(['ckpt_EM', 'epoch', 'bin'])
    df_bin.to_csv(base.format(''), index=False)
    print(f'per-bin EM saved: {base.format("")} and {base.format("detail_")}')

# ------------------------------------------------------------------
# Checkpoint cleanup (only with --is_all): DISABLED
# Deleting checkpoints here would make later runs (other seeds, other eval_p)
# evaluate only the checkpoints this run ranked best. Only the ranking is printed.
# ------------------------------------------------------------------
if is_all:
    n_keep = args.n_keep
    keep_epochs = list(sorted_avg_mean_loss_dict.keys())[:n_keep]

    deleted = []
    for epoch, path in epoch_to_path.items():
        if epoch not in keep_epochs:
            #os.remove(path)           # disabled: keep all checkpoints
            deleted.append((epoch, avg_mean_loss_dict[epoch]))

    print('-------------Checkpoint Cleanup ---------------')
    print(f'{len(keep_epochs)} best checkpoints (epochs): {keep_epochs}')
    print(f'{len(deleted)} other checkpoints (not deleted): {deleted}')
