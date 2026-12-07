"""Run a finetuned Psi0 policy open-loop over a recorded dataset and save the
predicted action chunks (input for residual-policy training).

Accepts either
  * a raw GR00T-WholeBodyControl recording (observation.state[43],
    observation.images.ego_view), e.g.
    third_party/GR00T-WholeBodyControl/outputs/handshake-with-coinft-clean, or
  * the Psi LeRobot conversion of it (states[43], observation.images.egocentric).
Raw GR00T state is packed into the Psi layout exactly like
scripts/data/raw_sonic_to_psi_lerobot.py does, so both give identical model inputs.

Model output is 80-D: action[0:64] (motion token) + action[64:78] (hand14) +
action[76:78] (duplicated right-hand pad, see the run's --data.transform.repack.action-keys).
Chunks are saved as the 78-D dataset action (motion_token64 + hand14).

Example:
  python residual/create_dataset.py \
      --run-dir ".runs/finetune/handshake-with-coinft-v6..flow1000.cosine.lr1.0e-04.b64.gpus1.handshake-with-coinft-v6" \
      --ckpt-step 40000 \
      --data-dir third_party/GR00T-WholeBodyControl/outputs/handshake-with-coinft-clean \
      --split holdout \
      --output-dir residual/action_chunks_coinft_v6
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from psi.config.config import LaunchConfig
from psi.config.transform import ActionStateTransform, Psi0ModelTransform
from psi.models.psi0 import Psi0Model
from psi.utils import pad_to_len, parse_args_to_tyro_config, seed_everything

REPO_ROOT = Path(__file__).resolve().parents[1]

# Same packing as scripts/data/raw_sonic_to_psi_lerobot.py (pack_psi_state):
# states[43] = qpos(29) + hand14, hands reordered from source to actuated order.
QPOS_SLICES = ((0, 15), (15, 22), (29, 36))
HAND_SLICES = ((22, 29), (36, 43))
SOURCE_TO_ACTUATED_HAND7 = (4, 5, 6, 0, 1, 2, 3)

DATASET_ACTION_DIM = 78  # motion_token64 + hand14

# Train/holdout split used for the v6 VLA (indices into the original 40-episode
# recording); see data/sonic/lerobot/handshake-holdout-clean/meta/split_source.json.
DEFAULT_SPLIT_FILE = (
    REPO_ROOT / "data/sonic/lerobot/handshake-holdout-clean/meta/split_source.json"
)


def pack_psi_state(source43: np.ndarray) -> np.ndarray:
    source43 = np.asarray(source43, dtype=np.float32)
    qpos = np.concatenate([source43[a:b] for a, b in QPOS_SLICES])
    hands = np.concatenate([source43[a:b] for a, b in HAND_SLICES]).reshape(2, 7)
    hands = hands[:, list(SOURCE_TO_ACTUATED_HAND7)].reshape(14)
    return np.concatenate([qpos, hands])


class DatasetChunkInferer:

    def __init__(
        self,
        run_dir: Path | str,
        ckpt_step: int | str = "latest",
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        num_inference_steps: int = 10,
        save_embeddings: bool = False,
        emb_layer: int = -1,
    ):
        self.run_dir = Path(run_dir)
        self.device = torch.device(device)
        self.num_inference_steps = num_inference_steps

        # 1. Load run config & seeds
        config_: LaunchConfig = parse_args_to_tyro_config(self.run_dir / "argv.txt")  # type: ignore
        conf = (self.run_dir / "run_config.json").open("r").read()
        self.launch_cfg = config_.model_validate_json(conf)
        seed_everything(self.launch_cfg.seed or 42)

        # 2. Load policy
        self.model = Psi0Model.from_pretrained(
            self.run_dir, ckpt_step, self.launch_cfg, device=device
        )
        self.model.to(self.device)
        self.model.eval()

        # 3. Model transforms
        self.maxmin: ActionStateTransform = self.launch_cfg.data.transform.field  # type: ignore
        self.model_transform: Psi0ModelTransform = self.launch_cfg.data.transform.model  # type: ignore
        self.action_dim = self.launch_cfg.model.action_dim  # type: ignore

        # 4. Pooled CLIP text embedding (global conditioning for --model.combined-temb).
        #    Use the run's cache (same frozen encoder output the model trained with),
        #    computing with CLIP only for instructions not in it.
        mcfg = self.launch_cfg.model  # type: ignore
        self.use_pooled = bool(getattr(mcfg, "combined_temb", False))
        self._pooled_cache: dict[str, torch.Tensor] = {}
        self._clip = None
        if self.use_pooled:
            cache_path = Path(getattr(mcfg, "pooled_cache_path", "") or "")
            if cache_path and not cache_path.is_absolute():
                cache_path = self.run_dir / cache_path
            if cache_path.is_file():
                self._pooled_cache = torch.load(cache_path, map_location="cpu")
                print(f"Loaded pooled CLIP cache ({len(self._pooled_cache)} entries) from {cache_path}")
        self._param_dtype = next(self.model.parameters()).dtype

        # 5. Optional per-frame VLM embedding: hidden state of layer `emb_layer` (-1 = last),
        #    mean-pooled over the image-token positions -> (D_h,) per frame. Captured with a
        #    forward hook so predict_action itself is untouched.
        self.save_embeddings = save_embeddings
        self._captured_emb = None
        if save_embeddings:
            vlm = self.model.vlm_model
            cfg = vlm.config
            img_tok = getattr(cfg, "image_token_id", None)
            if img_tok is None:
                img_tok = self.model.vlm_processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            self._image_token_id = int(img_tok)

            def hook(module, args, kwargs, output):
                ids = kwargs["input_ids"]
                hs = output.hidden_states[emb_layer].float()          # (B, L, D)
                mask = (ids == self._image_token_id).unsqueeze(-1).float()
                n = mask.sum(1).clamp_min(1)
                self._captured_emb = ((hs * mask).sum(1) / n).half().cpu().numpy()  # (B, D)

            vlm.register_forward_hook(hook, with_kwargs=True)
            print(f"Saving VLM embeddings: layer {emb_layer}, mean over image tokens "
                  f"(image_token_id={self._image_token_id})")

    def _pooled_projection(self, instruction: str) -> torch.Tensor | None:
        if not self.use_pooled:
            return None
        if instruction not in self._pooled_cache:
            print(f"WARNING: instruction not in pooled cache, encoding with CLIP: {instruction!r}")
            if self._clip is None:
                from transformers import CLIPTextModelWithProjection, CLIPTokenizer
                path = self.launch_cfg.model.pooled_text_encoder_path  # type: ignore
                self._clip_tok = CLIPTokenizer.from_pretrained(path)
                self._clip = CLIPTextModelWithProjection.from_pretrained(
                    path, torch_dtype=torch.bfloat16).to(self.device).eval()
            toks = self._clip_tok([instruction], padding=True, truncation=True,
                                  max_length=self._clip_tok.model_max_length,
                                  return_tensors="pt").to(self.device)
            self._pooled_cache[instruction] = self._clip(**toks).text_embeds[0].cpu()
        emb = self._pooled_cache[instruction]
        return emb.unsqueeze(0).to(self.device, dtype=self._param_dtype)  # (1, D)

    def _preprocess_image(self, bgr_frame: np.ndarray) -> list:
        from torchvision.transforms import v2

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        t = v2.Compose([self.model_transform.resize(), self.model_transform.center_crop()])
        return [t(pil_img)]

    def _preprocess_state(self, psi_state: np.ndarray) -> np.ndarray:
        """Psi-layout state (43,) -> normalized (1, 1, Ds), as serve_psi0_simple does."""
        obs = np.asarray(psi_state, dtype=np.float32)[np.newaxis, :]  # (To=1, Ds)
        if self.maxmin.pad_state_dim is not None:
            obs, _ = pad_to_len(obs, self.maxmin.pad_state_dim, dim=1)
        if self.maxmin.normalize_state:
            obs = self.maxmin.normalize_state_func(obs)
        return np.asarray(obs, dtype=np.float32)[np.newaxis]  # (B=1, To, Ds)

    @torch.no_grad()
    def predict_chunks(self, bgr_frames: list, psi_states: np.ndarray, instruction: str) -> np.ndarray:
        """Batched inference. Returns (denormalized chunks (B, Tp, 80), embeddings (B, D) or None)."""
        B = len(bgr_frames)
        processed_imgs = [self._preprocess_image(f) for f in bgr_frames]
        processed_obs = np.concatenate([self._preprocess_state(s) for s in psi_states])  # (B, To, Ds)

        instruction = instruction.lower()  # every repack transform lowercases it
        norm_actions = self.model.predict_action(
            observations=processed_imgs,
            states=torch.from_numpy(processed_obs).to(self.device),
            traj2ds=None,
            instructions=[instruction] * B,
            num_inference_steps=self.num_inference_steps,
            pooled_projections=self._pooled_projection(instruction).expand(B, -1),
        )
        norm_actions = norm_actions.reshape(B, -1, self.action_dim).float().cpu().numpy()
        emb, self._captured_emb = self._captured_emb, None
        return np.stack([self.maxmin.denormalize(a) for a in norm_actions]), emb

    def process_episode(
        self,
        video_path: Path,
        parquet_path: Path,
        output_dir: Path,
        instruction: str,
        episode_index: int,
        step_stride: int = 1,
        ctrl_hz: float = 30.0,
        extra_meta: dict | None = None,
        batch_size: int = 16,
        per_chunk_files: bool = True,
    ):
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(parquet_path).sort_values(by="frame_index").reset_index(drop=True)
        if "states" in df.columns:  # Psi LeRobot conversion
            states = np.stack(df["states"].to_numpy()).astype(np.float32)
        elif "observation.state" in df.columns:  # raw GR00T recording
            states = np.stack([pack_psi_state(s) for s in df["observation.state"]])
        else:
            raise KeyError(f"{parquet_path}: no 'states' or 'observation.state' column")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames != len(df):
            print(f"  WARNING: video has {total_frames} frames, parquet has {len(df)} rows")
        num_records = min(total_frames, len(df))

        dt = 1.0 / ctrl_hz
        print(f"Processing {num_records} aligned steps from {video_path}...")

        timestamps = df["timestamp"].to_numpy(dtype=np.float64)
        q_frames, q_actions, q_embs = [], [], []
        batch_idx, batch_frames = [], []

        def flush():
            if not batch_idx:
                return
            chunks, embs = self.predict_chunks(batch_frames, states[batch_idx], instruction)
            if self.save_embeddings:
                q_embs.extend(embs)
            q_frames.extend(batch_idx)
            q_actions.extend(chunks[:, :, :DATASET_ACTION_DIM])
            batch_idx.clear()
            batch_frames.clear()

        pbar = tqdm(total=(num_records + step_stride - 1) // step_stride, desc=f"ep {episode_index}", unit="chunk")
        for frame_idx in range(num_records):
            ret, frame = cap.read()
            if not ret:
                print(f"  WARNING: video ended early at frame {frame_idx}")
                break
            if frame_idx % step_stride != 0:
                continue
            batch_idx.append(frame_idx)
            batch_frames.append(frame)
            if len(batch_idx) == batch_size:
                flush()
                pbar.update(batch_size)
        n_last = len(batch_idx)
        flush()
        pbar.update(n_last)
        pbar.close()

        frame_index = np.asarray(q_frames, dtype=np.int64)               # (N,)
        actions = np.asarray(q_actions, dtype=np.float32)               # (N, Tp, 78)
        query_ts = timestamps[frame_index]                              # (N,)
        step_ts = query_ts[:, None] + dt * np.arange(actions.shape[1])  # (N, Tp)

        # One consolidated file per episode: chunk i was queried at frame_index[i].
        np.savez_compressed(
            output_dir / "chunks.npz",
            actions=actions,
            frame_index=frame_index,
            query_timestamp=query_ts,
            step_timestamps=step_ts,
            episode_index=episode_index,
        )

        if self.save_embeddings:
            # one row per query frame (row i <-> frame_index[i]); the residual manifest's
            # embedding_index points each frame at its query's row
            np.save(output_dir / "embeddings.npy", np.asarray(q_embs, dtype=np.float16))

        manifest = []
        if per_chunk_files:  # legacy layout, read by validate_action_chunks.py
            for i, fi in enumerate(frame_index):
                manifest.append({
                    "episode_index": episode_index,
                    "frame_index": int(fi),
                    "query_timestamp": float(query_ts[i]),
                    "actions": [
                        {"timestamp": float(ts), "action": a.tolist()}
                        for ts, a in zip(step_ts[i], actions[i])
                    ],
                })
                np.savez_compressed(
                    output_dir / f"chunk_frame_{fi:06d}.npz",
                    actions=actions[i],
                    query_timestamp=float(query_ts[i]),
                    step_timestamps=step_ts[i],
                    frame_index=int(fi),
                    episode_index=episode_index,
                )

        cap.release()

        if per_chunk_files:
            with open(output_dir / "episode_chunks_manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f)
        with open(output_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "episode_index": episode_index,
                "video": str(video_path),
                "parquet": str(parquet_path),
                "instruction": instruction,
                "step_stride": step_stride,
                "num_chunks": int(len(frame_index)),
                **(extra_meta or {}),
            }, f, indent=2)

        write_residual_manifest(output_dir, episode_index, video_path, parquet_path,
                                frame_index, query_ts, ctrl_hz)
        print(f"Saved {len(frame_index)} action chunks to {output_dir}")


def write_residual_manifest(out_dir: Path, episode_index: int, video: Path, parquet: Path,
                            frame_index: np.ndarray, query_ts: np.ndarray, ctrl_hz: float):
    """Per-episode manifest in the format residual/train_residual.py reads (--manifests).

    Each query group lists the frames that use that chunk until the next query
    (one frame per group at stride 1); embedding_index is the query's row in embeddings.npy.
    """
    frame_count = len(pd.read_parquet(parquet, columns=["frame_index"]))
    bounds = list(frame_index) + [frame_count]
    groups = []
    for i, q in enumerate(frame_index):
        groups.append({
            "episode_index": episode_index,
            "query_frame_index": int(q),
            "query_timestamp": float(query_ts[i]),
            "frames": [
                {"frame_index": f, "timestamp": f / ctrl_hz, "embedding_index": i}
                for f in range(int(q), int(bounds[i + 1]))
            ],
        })
    with open(out_dir / "residual_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "episode_index": episode_index,
            "source_marked_discarded": False,
            "video_path": str(video),
            "parquet_path": str(parquet),
            "chunks_path": str(out_dir / "chunks.npz"),
            "frame_count": frame_count,
            "source_frame_count": frame_count,
            "query_groups": groups,
        }, f)


def find_video_dir(data_dir: Path, chunk: str) -> Path:
    for key in ("observation.images.ego_view", "observation.images.egocentric"):
        d = data_dir / "videos" / chunk / key
        if d.is_dir():
            return d
    raise FileNotFoundError(f"No ego_view/egocentric video dir under {data_dir}/videos/{chunk}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--ckpt-step", default="40000")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--split", choices=["all", "train", "holdout"], default="all",
                    help="Episodes to run, by the VLA's train/holdout split (original indices)")
    ap.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    ap.add_argument("--episodes", type=int, nargs="*", help="Explicit episode indices (overrides --split)")
    ap.add_argument("--instruction", default=None,
                    help="Defaults to the task in <data-dir>/meta/tasks.jsonl (what the VLA trained on)")
    ap.add_argument("--stride", type=int, default=1, help="Query every Nth frame (1 = every frame)")
    ap.add_argument("--batch-size", type=int, default=16, help="Frames per forward pass")
    ap.add_argument("--no-per-chunk-files", action="store_true",
                    help="Only write episode_<N>/chunks.npz (skip per-frame npz + JSON manifest)")
    ap.add_argument("--num-inference-steps", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--save-embeddings", action="store_true",
                    help="Also write episode_<N>/embeddings.npy: (num_queries, 2048) float16, "
                         "VLM hidden state mean-pooled over image tokens")
    ap.add_argument("--emb-layer", type=int, default=-1,
                    help="VLM hidden-state index to pool (-1 = last layer)")
    ap.add_argument("--manifests-only", action="store_true",
                    help="Don't run the model: (re)write residual_manifest.json for episodes "
                         "already in --output-dir (their chunks.npz must exist)")
    a = ap.parse_args()

    data_dir = a.data_dir.resolve()
    info = json.load(open(data_dir / "meta/info.json"))
    chunks_size = info.get("chunks_size", 1000)
    episodes_meta = [json.loads(l) for l in open(data_dir / "meta/episodes.jsonl") if l.strip()]
    all_eps = sorted(e["episode_index"] for e in episodes_meta)

    split = json.load(open(a.split_file)) if a.split_file.exists() else None
    holdout = set(split["holdout_original_episodes"]) if split else set()
    train = set(split["train_original_episodes"]) if split else set()

    if a.episodes:
        eps = a.episodes
    elif a.split == "all":
        eps = all_eps
    else:
        if split is None:
            raise SystemExit(f"--split {a.split} needs {a.split_file}")
        if len(all_eps) != len(holdout) + len(train):
            raise SystemExit(
                f"{data_dir} has {len(all_eps)} episodes but the split covers "
                f"{len(holdout) + len(train)}; the split uses ORIGINAL indices, so point "
                "--data-dir at the full (unsplit) recording"
            )
        eps = sorted(holdout if a.split == "holdout" else train)

    instruction = a.instruction
    if instruction is None:
        tasks = [json.loads(l) for l in open(data_dir / "meta/tasks.jsonl") if l.strip()]
        instruction = tasks[0]["task"]
    print(f"Instruction: {instruction!r}")
    print(f"Episodes ({len(eps)}): {eps}")

    if a.manifests_only:
        for ep in eps:
            chunk = f"chunk-{ep // chunks_size:03d}"
            out = a.output_dir / f"episode_{ep}"
            if not (out / "chunks.npz").exists():
                print(f"Skipping episode {ep}: no {out / 'chunks.npz'}")
                continue
            d = np.load(out / "chunks.npz")
            write_residual_manifest(
                out, ep, find_video_dir(data_dir, chunk) / f"episode_{ep:06d}.mp4",
                data_dir / "data" / chunk / f"episode_{ep:06d}.parquet",
                d["frame_index"], d["query_timestamp"], float(info.get("fps", 30)))
            print(f"Wrote {out / 'residual_manifest.json'}")
        return

    inferer = DatasetChunkInferer(
        run_dir=a.run_dir, ckpt_step=a.ckpt_step, device=a.device,
        num_inference_steps=a.num_inference_steps,
        save_embeddings=a.save_embeddings, emb_layer=a.emb_layer,
    )

    a.output_dir.mkdir(parents=True, exist_ok=True)
    with open(a.output_dir / "run_info.json", "w") as f:
        json.dump({
            "run_dir": str(a.run_dir.resolve()), "ckpt_step": a.ckpt_step,
            "data_dir": str(data_dir), "episodes": eps, "split": a.split,
            "holdout_original_episodes": sorted(holdout),
            "instruction": instruction, "stride": a.stride,
            "num_inference_steps": a.num_inference_steps,
            "action_layout": "motion_token[0:64] + hand14[64:78]",
        }, f, indent=2)

    for n, ep in enumerate(eps):
        chunk = f"chunk-{ep // chunks_size:03d}"
        name = f"episode_{ep:06d}"
        video = find_video_dir(data_dir, chunk) / f"{name}.mp4"
        parquet = data_dir / "data" / chunk / f"{name}.parquet"
        out = a.output_dir / f"episode_{ep}"

        if not video.exists() or not parquet.exists():
            print(f"Skipping {name}: missing {video if not video.exists() else parquet}")
            continue
        done = (out / "chunks.npz").exists() and (not a.save_embeddings or (out / "embeddings.npy").exists())
        if done and not a.overwrite:
            print(f"Skipping {name}: already done ({out})")
            continue

        tag = "holdout" if ep in holdout else ("train" if ep in train else "unknown")
        print(f"\n{'=' * 60}\n{name} [{tag}] ({n + 1}/{len(eps)})\n{'=' * 60}")
        inferer.process_episode(
            video_path=video, parquet_path=parquet, output_dir=out,
            instruction=instruction, episode_index=ep,
            step_stride=a.stride, ctrl_hz=float(info.get("fps", 30)),
            extra_meta={"split": tag},
            batch_size=a.batch_size, per_chunk_files=not a.no_per_chunk_files,
        )

    print("\nFinished processing all episodes.")


if __name__ == "__main__":
    main()
