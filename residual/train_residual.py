#!/usr/bin/env python
"""
Train a 3-layer residual MLP that sits on top of a VLA.

Sample construction (all indices are teleop frames):
  - VLA chunk predicted at frame t (f0), step j  ->  a_hat = chunk[j]  (planned for frame t+j)
  - delta sampled per __getitem__ (re-drawn every epoch), so the robot is "ahead/behind" the chunk
  - k = t + j + delta
  - inputs : a_hat (or whole chunk), j, obs[k], obs[k] - obs[t], optional force history strictly before k
  - target : teleop action at frame k
  - output : a_hat + residual,  loss = MSE(a_hat + residual, target)  (computed in normalized residual space)

IMPORTANT: the chunks file should come from a VLA that did NOT train on those episodes
(holdout / k-fold VLAs), otherwise the residual target is ~0 and the MLP learns nothing useful.

Ablation ladder (--inputs):
  chunk      : chunk + j only                (VLA bias correction)
  obs        : + observation features        (state feedback)
  obs_force  : + force history               (needs --force_key)
Video embeddings are added to any mode when --emb_pattern is given.

Data layout (one embeddings_manifest.json per episode):
  manifest -> parquet_path (per-frame teleop data), query_groups (one per VLA query, every 5 frames),
              per-frame embedding_index; episodes with source_marked_discarded=true are skipped.
  chunks   -> one .npz per query frame, located with --chunk_pattern.
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ----------------------------------------------------------------------------- data loading
def remap(path, path_map):
    """Manifests store absolute paths from the recording machine; rewrite prefixes if the data moved."""
    for old, new in path_map:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def load_array(path, key=None):
    """.npy, or .npz holding one array (or the one named `key`) -> float32 array."""
    a = np.load(path)
    if hasattr(a, "files"):
        if key is None:
            if len(a.files) != 1:
                raise ValueError(f"{path} holds arrays {a.files}; pass --npz_key / --emb_key to pick one")
            key = a.files[0]
        a = a[key]
    return np.asarray(a, dtype=np.float32)


def load_manifests(patterns):
    """Each manifest is one episode (or a list of episodes). Episodes marked discarded are dropped."""
    paths = sorted(p for pat in patterns for p in glob.glob(pat))
    if not paths:
        raise SystemExit(f"no manifest files match {patterns}")
    kept, skipped = [], 0
    for p in paths:
        with open(p) as f:
            m = json.load(f)
        for ep in (m if isinstance(m, list) else [m]):
            if ep.get("source_marked_discarded"):
                skipped += 1
            else:
                kept.append(ep)
    print(f"manifests: {len(kept)} episodes kept, {skipped} marked discarded (skipped)")
    return kept


def load_episode(m, args):
    """One manifest -> (episode_index, per-frame arrays, [(episode, query_frame, chunk), ...])."""
    e = int(m["episode_index"])
    df = pd.read_parquet(remap(m["parquet_path"], args.path_map)).sort_values("frame_index")
    T = len(df)
    if T != m["frame_count"] or not np.array_equal(df["frame_index"].to_numpy(), np.arange(T)):
        raise ValueError(f"episode {e}: parquet has {T} frames (or non-contiguous frame_index), "
                         f"manifest says {m['frame_count']}")

    def col(key):
        # nested list columns (e.g. coinft_ft_filtered, (2, 6)) come back as object arrays of arrays
        def flat(v):
            v = np.stack(v) if isinstance(v, np.ndarray) and v.dtype == object else v
            return np.asarray(v, dtype=np.float32).reshape(-1)
        return np.stack([flat(v) for v in df[key].to_numpy()])

    ep = dict(obs=np.concatenate([col(k) for k in args.obs_keys.split(",")], axis=1),
              act=col(args.action_key),
              force=col(args.force_key) if args.use_force else None)

    if args.use_emb:  # per-frame video embedding, looked up through the manifest's embedding_index
        emb = load_array(remap(args.emb_pattern.format(ep=e), args.path_map), args.emb_key)
        idx = np.arange(T)
        for g in m["query_groups"]:
            for fr in g["frames"]:
                idx[fr["frame_index"]] = fr["embedding_index"]
        if idx.max() >= len(emb):
            raise ValueError(f"episode {e}: manifest points at embedding {idx.max()} but only {len(emb)} exist")
        ep["emb"] = emb[idx]

    chunks = []
    if "{frame" not in args.chunk_pattern:
        # one file per episode (create_dataset.py's chunks.npz): actions (N, Tp, Da) + frame_index (N,)
        z = np.load(remap(args.chunk_pattern.format(ep=e), args.path_map))
        by_frame = {int(f): i for i, f in enumerate(z["frame_index"])}
        acts = np.asarray(z[args.npz_key or "actions"], dtype=np.float32)
        for g in m["query_groups"]:
            q = g["query_frame_index"]
            if q not in by_frame:
                raise ValueError(f"episode {e}: no chunk for query frame {q} in {args.chunk_pattern}")
            chunks.append((e, q, acts[by_frame[q], :, :args.act_dim]))
        return e, ep, chunks

    for g in m["query_groups"]:
        q = g["query_frame_index"]
        pred = load_array(remap(args.chunk_pattern.format(ep=e, frame=q), args.path_map), args.npz_key)
        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]
        chunks.append((e, q, pred[:, :args.act_dim]))
    return e, ep, chunks


# ----------------------------------------------------------------------------- dataset
class ResidualDataset(Dataset):
    """train=True: delta is re-sampled on every access. train=False: fixed (chunk, j, delta) grid."""

    def __init__(self, eps, chunks, args, train, eval_deltas=()):
        self.eps, self.chunks, self.args, self.train = eps, chunks, args, train
        self.items = []
        for ci, (e, f0, pred) in enumerate(chunks):
            T = len(eps[e]["act"])
            for j in range(min(args.horizon, len(pred))):
                k0 = f0 + j + args.align_shift
                if not (0 <= k0 < T):
                    continue
                if train:
                    self.items.append((ci, j, None))
                else:
                    for d in eval_deltas:
                        if 0 <= k0 + d < T:
                            self.items.append((ci, j, d))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        a = self.args
        ci, j, delta = self.items[idx]
        e, f0, pred = self.chunks[ci]
        ep = self.eps[e]
        T = len(ep["act"])
        k0 = f0 + j + a.align_shift
        if delta is None:  # sample so that k stays inside the episode
            lo = max(-a.delta_max, -k0)
            hi = min(a.delta_max, T - 1 - k0)
            delta = random.randint(lo, hi)
        k = k0 + delta

        a_hat = pred[j]
        feats = [pred.reshape(-1) if a.full_chunk else a_hat, np.array([j / max(a.horizon - 1, 1)], np.float32)]
        if a.use_obs:
            feats += [ep["obs"][k], ep["obs"][k] - ep["obs"][f0]]
        if a.use_emb:
            feats.append(ep["emb"][k])
        if a.use_force:
            # strictly before the target frame k (no leakage), clamped at episode start
            hist_idx = np.clip(np.arange(k - a.force_hist, k), 0, T - 1)
            feats.append(ep["force"][hist_idx].reshape(-1))
        x = np.concatenate(feats).astype(np.float32)
        return (torch.from_numpy(x), torch.from_numpy(a_hat), torch.from_numpy(ep["act"][k]), j, delta)


# ----------------------------------------------------------------------------- model
class ResidualMLP(nn.Module):
    """Three Linear layers. Last layer is zero-initialised so the policy starts as identity on top of the VLA."""

    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------------- stats / eval
def compute_stats(ds, args, n_max=300_000):
    loader = DataLoader(ds, batch_size=1024, shuffle=True, num_workers=args.workers)
    sx = sxx = sr = srr = 0.0
    n = 0
    for x, a_hat, tgt, _, _ in loader:
        x, r = x.double(), (tgt - a_hat).double()
        sx, sxx = sx + x.sum(0), sxx + (x ** 2).sum(0)
        sr, srr = sr + r.sum(0), srr + (r ** 2).sum(0)
        n += len(x)
        if n >= n_max:
            break
    xm, rm = sx / n, sr / n
    xs = (sxx / n - xm ** 2).clamp_min(0).sqrt().clamp_min(1e-3)  # floor: constant dims (e.g. zero hand joints)
    rs = (srr / n - rm ** 2).clamp_min(0).sqrt().clamp_min(1e-3)
    return {k: v.float() for k, v in dict(x_mean=xm, x_std=xs, r_mean=rm, r_std=rs).items()}


@torch.no_grad()
def evaluate(model, loader, stats, device):
    model.eval()
    by_delta, by_j = {}, {}
    tot = [0.0, 0.0, 0]
    for x, a_hat, tgt, j, delta in loader:
        x, a_hat, tgt = x.to(device), a_hat.to(device), tgt.to(device)
        res = model((x - stats["x_mean"]) / stats["x_std"]) * stats["r_std"] + stats["r_mean"]
        base = ((a_hat - tgt) ** 2).mean(1).cpu().numpy()
        mdl = ((a_hat + res - tgt) ** 2).mean(1).cpu().numpy()
        for b, m, jj, dd in zip(base, mdl, j.tolist(), delta.tolist()):
            for table, key in ((by_delta, dd), (by_j, jj // 10)):
                s = table.setdefault(key, [0.0, 0.0, 0])
                s[0] += b; s[1] += m; s[2] += 1
            tot[0] += b; tot[1] += m; tot[2] += 1
    return tot[0] / tot[2], tot[1] / tot[2], by_delta, by_j


def report(by_delta, by_j):
    print("  by delta (frames):  baseline    model    change")
    for d in sorted(by_delta):
        b, m, n = by_delta[d]
        print(f"    {d:+4d}            {b/n:.3e}  {m/n:.3e}  {100*(m-b)/b:+6.1f}%  (n={n})")
    print("  by chunk step j:")
    for g in sorted(by_j):
        b, m, n = by_j[g]
        print(f"    j in [{10*g:2d},{10*g+9:2d}]     {b/n:.3e}  {m/n:.3e}  {100*(m-b)/b:+6.1f}%")


# ----------------------------------------------------------------------------- main
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--manifests", nargs="+", required=True,
                   help="embeddings_manifest.json file(s) or globs, one per episode (discarded episodes are skipped)")
    p.add_argument("--chunk_pattern", required=True,
                   help="path template for chunk files: per chunk, e.g. '/data/ep{ep}/chunk_frame_{frame:06d}.npz', or per "
                        "episode (no {frame}), e.g. 'action_chunks/episode_{ep}/chunks.npz' "
                        "(chunks must come from an out-of-fold / holdout VLA!)")
    p.add_argument("--npz_key", default=None, help="array name inside the chunk .npz, if it holds more than one")
    p.add_argument("--emb_pattern", default=None,
                   help="path template for the per-episode embedding array (.npy/.npz), e.g. "
                        "'/data/emb/ep{ep:06d}.npy'; omit to skip video embeddings")
    p.add_argument("--emb_key", default=None, help="array name inside the embedding .npz")
    p.add_argument("--emb_pca", type=int, default=32,
                   help="project embeddings to this many PCA dims (per-dim z-scored first), fitted on TRAIN "
                        "episodes only (0 = raw). Deploy: z = (emb - emb_pca_mean) @ emb_pca_W from the checkpoint")
    p.add_argument("--path_map", action="append", default=[], metavar="OLD=NEW",
                   help="rewrite a path prefix stored in the manifests (repeatable)")
    p.add_argument("--out", default="residual_mlp.pt")
    p.add_argument("--inputs", choices=["chunk", "obs", "obs_force"], default="obs")
    p.add_argument("--obs_keys", default="observation.state")
    p.add_argument("--action_key", default="action.motion_token")
    p.add_argument("--force_key", default=None)
    p.add_argument("--force_hist", type=int, default=5, help="frames of force history, ending at k-1")
    p.add_argument("--act_dim", type=int, default=64, help="drops the zero padding of the VLA chunk")
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--full_chunk", action="store_true", help="feed whole flattened chunk instead of only chunk[j]")
    p.add_argument("--align_shift", type=int, default=0, help="chunk step j <-> teleop frame t+j+shift")
    p.add_argument("--delta_max", type=int, default=4, help="train delta ~ U[-dmax, dmax]; match your latency")
    p.add_argument("--eval_deltas", default="-4,-2,0,2,4")
    p.add_argument("--val_frac", type=float, default=0.2, help="fraction of episodes for validation")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.use_obs = args.inputs in ("obs", "obs_force")
    args.use_force = args.inputs == "obs_force"
    args.use_emb = args.emb_pattern is not None
    args.path_map = [tuple(s.split("=", 1)) for s in args.path_map]
    if args.use_force and not args.force_key:
        raise SystemExit("--inputs obs_force needs --force_key")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eps, chunks = {}, []
    for m in load_manifests(args.manifests):
        e, ep, ch = load_episode(m, args)
        if e in eps:
            raise SystemExit(f"episode {e} appears in more than one manifest")
        eps[e] = ep
        chunks += ch
    print(f"loaded {len(eps)} episodes, {len(chunks)} chunks")

    # split by EPISODE, never by sample
    ep_ids = sorted({c[0] for c in chunks})
    random.Random(args.seed).shuffle(ep_ids)
    n_val = max(1, int(len(ep_ids) * args.val_frac))
    val_eps, train_eps = set(ep_ids[:n_val]), set(ep_ids[n_val:])
    print(f"episodes: {len(train_eps)} train / {len(val_eps)} val")

    if args.use_emb and args.emb_pca > 0:
        # fit on train-episode frames only, so val episodes don't leak into the projection
        # z-score each dim first: VLM hidden states have a few "massive activation" dims
        # (mean ~1e3, std ~500 vs a median std ~7) that would otherwise own the top components
        X = np.concatenate([eps[e]["emb"] for e in sorted(train_eps)]).astype(np.float64)
        mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3)
        _, S, Vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
        W = Vt[:args.emb_pca].T / sd[:, None]                      # (D, k), folds in the 1/sd
        var = (S[:args.emb_pca] ** 2).sum() / (S ** 2).sum()
        for ep in eps.values():
            ep["emb"] = ((ep["emb"] - mu) @ W).astype(np.float32)
        args.emb_pca_mean, args.emb_pca_W = mu.astype(np.float32), W.astype(np.float32)
        print(f"embeddings: PCA {X.shape[1]} -> {args.emb_pca} dims ({100 * var:.1f}% of train variance)")

    eval_deltas = [int(d) for d in args.eval_deltas.split(",")]
    train_ds = ResidualDataset(eps, [c for c in chunks if c[0] in train_eps], args, train=True)
    val_ds = ResidualDataset(eps, [c for c in chunks if c[0] in val_eps], args, train=False, eval_deltas=eval_deltas)
    print(f"samples: {len(train_ds)} train (delta resampled each epoch) / {len(val_ds)} val")

    stats = {k: v.to(device) for k, v in compute_stats(train_ds, args).items()}
    in_dim = train_ds[0][0].shape[0]
    model = ResidualMLP(in_dim, args.hidden, args.act_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False, num_workers=args.workers)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        run, nb = 0.0, 0
        for x, a_hat, tgt, _, _ in train_loader:
            x, a_hat, tgt = x.to(device), a_hat.to(device), tgt.to(device)
            target_n = (tgt - a_hat - stats["r_mean"]) / stats["r_std"]
            loss = F.mse_loss(model((x - stats["x_mean"]) / stats["x_std"]), target_n)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run, nb = run + loss.item(), nb + 1
        sched.step()

        base, mdl, _, _ = evaluate(model, val_loader, stats, device)
        print(f"epoch {epoch:03d} | train(norm) {run/nb:.4f} | val raw MSE: baseline {base:.3e} "
              f"model {mdl:.3e} ({100*(mdl-base)/base:+.1f}%)")
        if mdl < best:
            best = mdl
            pca = {k: torch.from_numpy(getattr(args, k)) for k in ("emb_pca_mean", "emb_pca_W") if hasattr(args, k)}
            torch.save(dict(model=model.state_dict(), in_dim=in_dim, emb_pca=pca,
                            args={k: v for k, v in vars(args).items() if k not in pca},
                            stats={k: v.cpu() for k, v in stats.items()}), args.out)

    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["model"])
    base, mdl, by_delta, by_j = evaluate(model, val_loader, stats, device)
    print(f"\nbest checkpoint ({args.inputs}): baseline {base:.3e} -> model {mdl:.3e}")
    report(by_delta, by_j)
    print(f"saved to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()