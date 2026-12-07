"""Replay a trained residual on a residual-validation episode and plot it.
Run from residual/:  python plot_residual_demo.py residual_demo.png
Uses residual_obs_force_emb.pt; new VLA chunk every 30 frames (as deployed), delta=0.
Plots the 3 motion-token dims with the most expert variance."""
import sys, random, argparse, numpy as np, torch
sys.path.insert(0, ".")
import train_residual as tr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ck = torch.load("residual_obs_force_emb.pt", weights_only=False)
a = argparse.Namespace(**ck["args"])
a.path_map = [tuple(x) for x in a.path_map]
eps, chunks = {}, []
for m in tr.load_manifests(a.manifests):
    e, ep, ch = tr.load_episode(m, a); eps[e] = ep; chunks += ch
ids = sorted({c[0] for c in chunks}); random.Random(a.seed).shuffle(ids)
val = sorted(ids[:max(1, int(len(ids) * a.val_frac))]); print("val episodes:", val)
mu, W = ck["emb_pca"]["emb_pca_mean"].numpy(), ck["emb_pca"]["emb_pca_W"].numpy()
for ep in eps.values(): ep["emb"] = ((ep["emb"] - mu) @ W).astype(np.float32)

model = tr.ResidualMLP(ck["in_dim"], a.hidden, a.act_dim, a.dropout); model.load_state_dict(ck["model"]); model.eval()
st = ck["stats"]
e = val[0]; ep = eps[e]; T = len(ep["act"])
cmap = {(c[0], c[1]): c[2] for c in chunks}
# deployment-like: new chunk every 30 frames, execute steps j=0..29, delta=0
items = [(e, k - k % 30, k % 30) for k in range(T)]
a.align_shift = 0
ds = tr.ResidualDataset(eps, [(e, t, cmap[(e, t)]) for t in range(0, T, 30)], a, train=False, eval_deltas=[0])
X, AH, TG = [], [], []
for i in range(len(ds)):
    x, ah, tg, j, d = ds[i]; X.append(x); AH.append(ah); TG.append(tg)
X, AH, TG = torch.stack(X), torch.stack(AH).numpy(), torch.stack(TG).numpy()
with torch.no_grad():
    R = (model((X - st["x_mean"]) / st["x_std"]) * st["r_std"] + st["r_mean"]).numpy()
OUT = AH + R
k = 400
print(f"\nepisode {e}, frame {k} (chunk from frame {k - k % 30}, step j={k % 30}); first 6 of 64 motion-token dims:")
print("  VLA a_hat      ", np.round(AH[k, :6], 3)); print("  residual       ", np.round(R[k, :6], 3))
print("  VLA + residual ", np.round(OUT[k, :6], 3)); print("  expert target  ", np.round(TG[k, :6], 3))
print(f"\nepisode-wide MSE  VLA {((AH-TG)**2).mean():.3e}   VLA+residual {((OUT-TG)**2).mean():.3e}")
print(f"residual size: mean |r| {np.abs(R).mean():.3f}  vs mean |expert| {np.abs(TG).mean():.3f}")
jerk = lambda A: np.abs(np.diff(A, axis=0)).mean()
print(f"frame-to-frame change: expert {jerk(TG):.4f}  VLA {jerk(AH):.4f}  VLA+residual {jerk(OUT):.4f}")
dims = np.argsort(TG.std(0))[-3:][::-1]
fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for ax, d in zip(axs, dims):
    ax.plot(TG[:, d], "k", lw=2, label="expert (teleop)"); ax.plot(AH[:, d], "tab:orange", lw=1, label="VLA chunk")
    ax.plot(OUT[:, d], "tab:blue", lw=1, label="VLA + residual")
    for t in range(0, T, 30): ax.axvline(t, color="0.85", lw=0.5, zorder=0)
    ax.set_ylabel(f"token dim {d}")
axs[0].legend(loc="upper right"); axs[0].set_title(f"Holdout episode {e} (residual val), new VLA chunk every 30 frames (grey lines)")
axs[-1].set_xlabel("frame (30 Hz)"); plt.tight_layout(); plt.savefig(sys.argv[1], dpi=110); print("plot:", sys.argv[1])
