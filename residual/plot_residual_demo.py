#!/usr/bin/env python
"""Replay a trained residual policy on one episode and plot VLA vs VLA+residual vs expert.

Open-loop replay of a recorded demo, imitating deployment:
  * a new VLA chunk every --exec_horizon frames (chunk made at frame t covers t .. t+29)
  * for each frame k, with t = chunk start and j = k - t, the residual input is built
    exactly as in training (chunk[j], j, state, state change since t, force history,
    PCA'd VLM embedding if the checkpoint used one), with no timing shift (delta = 0)
  * output = chunk[j] + residual
Plots the motion-token dims with the most expert variance in that episode (or --dims).
The VLA's last chunk is drawn dashed past the end of the recording (no expert or
residual exists there, since both need recorded frames).

Usage (from anywhere):
  python residual/plot_residual_demo.py
  python residual/plot_residual_demo.py --ckpt residual/residual_obs_force_emb.pt --episode 31 --out ep31.png
  python residual/plot_residual_demo.py --dims 35 41 59 12
Default episode: the first residual-validation episode of the checkpoint's own split.
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_residual as tr  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, default=HERE / "residual_obs_force_emb.pt")
    p.add_argument("--episode", type=int, default=None, help="episode index (default: first val episode)")
    p.add_argument("--dims", type=int, nargs="*", default=None, help="token dims to plot (default: top-3 by expert std)")
    p.add_argument("--n_dims", type=int, default=3)
    p.add_argument("--exec_horizon", type=int, default=30, help="frames between VLA queries")
    p.add_argument("--frame", type=int, default=400, help="frame for the printed example")
    p.add_argument("--out", type=Path, default=HERE / "residual_demo.png")
    args = p.parse_args()
    ckpt_path, out_path = args.ckpt.resolve(), args.out.resolve()

    # the checkpoint stores manifest/chunk paths relative to the directory training ran in (residual/)
    os.chdir(HERE)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = argparse.Namespace(**ck["args"])
    a.path_map = [tuple(x) for x in a.path_map]
    a.align_shift = 0

    eps, chunks = {}, []
    for m in tr.load_manifests(a.manifests):
        e, ep, ch = tr.load_episode(m, a)
        eps[e] = ep
        chunks += ch

    # same episode split as training (train_residual.py main)
    ids = sorted({c[0] for c in chunks})
    random.Random(a.seed).shuffle(ids)
    val = sorted(ids[:max(1, int(len(ids) * a.val_frac))])
    e = args.episode if args.episode is not None else val[0]
    if e not in eps:
        raise SystemExit(f"episode {e} not in the checkpoint's manifests ({sorted(eps)})")
    tag = "residual val" if e in val else "residual TRAIN (seen in training: optimistic)"
    print(f"val episodes: {val}; plotting episode {e} [{tag}]")

    pca = ck.get("emb_pca") or {}
    if a.use_emb and pca:
        mu, W = pca["emb_pca_mean"].numpy(), pca["emb_pca_W"].numpy()
        for ep in eps.values():
            ep["emb"] = ((ep["emb"] - mu) @ W).astype(np.float32)

    model = tr.ResidualMLP(ck["in_dim"], a.hidden, a.act_dim, a.dropout)
    model.load_state_dict(ck["model"])
    model.eval()
    st = ck["stats"]

    # deployment-like: one chunk per exec_horizon frames, steps j = 0..H-1, delta = 0
    H = args.exec_horizon
    ep = eps[e]
    T = len(ep["act"])
    cmap = {(c[0], c[1]): c[2] for c in chunks}
    starts = list(range(0, T, H))
    missing = [t for t in starts if (e, t) not in cmap]
    if missing:
        raise SystemExit(f"no chunk saved for query frames {missing[:5]}... (generate chunks at stride 1)")
    ds = tr.ResidualDataset(eps, [(e, t, cmap[(e, t)][:H]) for t in starts], a, train=False, eval_deltas=[0])
    X, AH, TG, K = [], [], [], []
    for i in range(len(ds)):
        x, ah, tg, j, d = ds[i]
        X.append(x); AH.append(ah); TG.append(tg)
    X, AH, TG = torch.stack(X), torch.stack(AH).numpy(), torch.stack(TG).numpy()
    with torch.no_grad():
        R = (model((X - st["x_mean"]) / st["x_std"]) * st["r_std"] + st["r_mean"]).numpy()
    OUT = AH + R
    assert len(OUT) == T, (len(OUT), T)

    k = min(args.frame, T - 1)
    print(f"\nepisode {e}, frame {k} (chunk from frame {k - k % H}, step j={k % H}); first 6 of {a.act_dim} token dims:")
    print("  VLA a_hat      ", np.round(AH[k, :6], 3))
    print("  residual       ", np.round(R[k, :6], 3))
    print("  VLA + residual ", np.round(OUT[k, :6], 3))
    print("  expert target  ", np.round(TG[k, :6], 3))
    print(f"\nepisode-wide MSE  VLA {((AH - TG) ** 2).mean():.3e}   VLA+residual {((OUT - TG) ** 2).mean():.3e}")
    print(f"residual size: mean |r| {np.abs(R).mean():.3f}  vs mean |expert| {np.abs(TG).mean():.3f}")
    jerk = lambda A: np.abs(np.diff(A, axis=0)).mean()
    print(f"frame-to-frame change: expert {jerk(TG):.4f}  VLA {jerk(AH):.4f}  VLA+residual {jerk(OUT):.4f}")

    dims = args.dims or list(np.argsort(TG.std(0))[-args.n_dims:][::-1])
    last_t = starts[-1]
    tail = cmap[(e, last_t)][:H]                      # last chunk, incl. steps past the recording
    tail_x = np.arange(last_t, last_t + len(tail))

    fig, axs = plt.subplots(len(dims), 1, figsize=(11, 2.7 * len(dims)), sharex=True, squeeze=False)
    for ax, d in zip(axs[:, 0], dims):
        ax.plot(TG[:, d], "k", lw=2, label="expert (teleop)")
        ax.plot(AH[:, d], "tab:orange", lw=1, label="VLA chunk")
        ax.plot(tail_x[T - last_t - 1:], tail[T - last_t - 1:, d], "tab:orange", lw=1, ls="--",
                label="VLA plan past end of recording")
        ax.plot(OUT[:, d], "tab:blue", lw=1, label="VLA + residual")
        for t in starts:
            ax.axvline(t, color="0.85", lw=0.5, zorder=0)
        ax.axvline(T - 1, color="tab:red", lw=0.8, ls=":")
        ax.set_ylabel(f"token dim {d}")
    axs[0, 0].legend(loc="upper right", fontsize=8)
    axs[0, 0].set_title(f"Episode {e} ({tag}); new VLA chunk every {H} frames (grey), end of recording (red)")
    axs[-1, 0].set_xlabel("frame (30 Hz)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    print("plot:", out_path)


if __name__ == "__main__":
    main()
