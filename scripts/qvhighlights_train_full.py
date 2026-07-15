#!/usr/bin/env python3
"""Run CD-QALE Network-A pretraining and Network-B router training on QVHighlights.

The stock training modules read global config objects. This wrapper mutates the
same config objects at runtime so you can train on a QVHighlights data root
without editing config.py.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(repo_root()))

from config import TRN_CFG  # noqa: E402
from data.dataset import make_pretrain_loader, make_router_loader  # noqa: E402
from models.network_a import CDEncoder  # noqa: E402
from models.network_b import CDQALERouter  # noqa: E402
from train import pretrain_encoder as pretrain_mod  # noqa: E402
from train import train_router as router_mod  # noqa: E402


def patch_safe_negative_sampler() -> None:
    """Avoid infinite loops when a short video has fewer negatives than requested."""

    def safe_sample(self, gop_vectors: torch.Tensor, pos_mask: torch.Tensor, epoch: int) -> torch.Tensor:
        n_gops = len(gop_vectors)
        pos_indices = torch.where(pos_mask)[0].tolist()
        non_pos = [i for i in range(n_gops) if not bool(pos_mask[i])]
        if not non_pos:
            return torch.tensor([], dtype=torch.long)

        neg_indices: list[int] = []

        def add_many(candidates: list[int], k: int, sample_random: bool = True) -> None:
            candidates = [c for c in candidates if c in non_pos]
            if not candidates or k <= 0:
                return
            if sample_random and len(candidates) > k:
                candidates = random.sample(candidates, k)
            else:
                candidates = candidates[:k]
            for c in candidates:
                if c not in neg_indices:
                    neg_indices.append(c)

        add_many(non_pos, min(self.n_easy, len(non_pos)), sample_random=True)

        if epoch >= self.cfg.hard_neg_start_epoch and pos_indices:
            pos_vec = gop_vectors[pos_indices].mean(0, keepdim=True)
            non_pos_vecs = gop_vectors[non_pos]
            sims = torch.nn.functional.cosine_similarity(
                non_pos_vecs, pos_vec.expand(len(non_pos), -1), dim=-1
            )
            k = min(self.n_hard, len(non_pos))
            hard = [non_pos[i] for i in sims.topk(k).indices.tolist()]
            add_many(hard, k, sample_random=False)

        if epoch >= self.cfg.tadj_neg_start_epoch and pos_indices:
            tadj: list[int] = []
            for p in pos_indices:
                for offset in (-2, -1, 1, 2):
                    c = p + offset
                    if 0 <= c < n_gops and not bool(pos_mask[c]) and c not in tadj:
                        tadj.append(c)
            add_many(tadj, min(self.n_tadj, len(tadj)), sample_random=True)

        remaining = [i for i in non_pos if i not in neg_indices]
        random.shuffle(remaining)
        for c in remaining:
            if len(neg_indices) >= self.n_neg:
                break
            neg_indices.append(c)

        # If the video simply has fewer negatives than requested, return all available negatives.
        return torch.tensor(neg_indices[: min(self.n_neg, len(neg_indices))], dtype=torch.long)

    router_mod.NegativeSampler.sample = safe_sample


def configure(args: argparse.Namespace) -> None:
    TRN_CFG.data_root = str(args.data_root.expanduser().resolve())
    TRN_CFG.oracle_file = str(args.oracle_file.expanduser().resolve())
    TRN_CFG.checkpoint_dir = str(args.checkpoint_dir.expanduser().resolve())
    TRN_CFG.device = args.device
    TRN_CFG.num_workers = args.num_workers
    TRN_CFG.seed = args.seed
    TRN_CFG.pretrain_epochs = args.pretrain_epochs
    TRN_CFG.pretrain_batch_size = args.pretrain_batch_size
    TRN_CFG.pretrain_lr = args.pretrain_lr
    TRN_CFG.router_epochs = args.router_epochs
    TRN_CFG.router_lr = args.router_lr
    TRN_CFG.router_batch_size = 1  # RouterDataset has variable-length GOP sequences.
    TRN_CFG.w_listnet = args.w_listnet
    TRN_CFG.w_align = args.w_align
    TRN_CFG.warmup_steps = args.warmup_steps
    TRN_CFG.save_every = args.save_every

    Path(TRN_CFG.checkpoint_dir).mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CD-QALE end-to-end on prepared QVHighlights features/oracle labels")
    p.add_argument("--data-root", type=Path, required=True, help="Root containing features/ and clip_targets/")
    p.add_argument("--oracle-file", type=Path, required=True, help="Training oracle_labels.json")
    p.add_argument("--val-oracle-file", type=Path, default=None, help="Optional official validation oracle_labels.json; if set, train/val loaders use full train/val files instead of a 90/10 split")
    p.add_argument("--checkpoint-dir", type=Path, required=True, help="Where checkpoints/histories are saved")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Training device")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pretrain-epochs", type=int, default=2)
    p.add_argument("--pretrain-batch-size", type=int, default=128)
    p.add_argument("--pretrain-lr", type=float, default=1e-3)
    p.add_argument("--router-epochs", type=int, default=5)
    p.add_argument("--router-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--w-listnet", type=float, default=0.0, help="Use 0 for small QVHL smoke runs; increase for larger runs")
    p.add_argument("--w-align", type=float, default=0.0)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--skip-pretrain", action="store_true", help="Only run router training; requires --encoder-checkpoint")
    p.add_argument("--encoder-checkpoint", type=Path, default=None, help="Optional encoder checkpoint for router training")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure(args)
    patch_safe_negative_sampler()

    random.seed(TRN_CFG.seed)
    np.random.seed(TRN_CFG.seed)
    torch.manual_seed(TRN_CFG.seed)

    device = torch.device(TRN_CFG.device if torch.cuda.is_available() and TRN_CFG.device == "cuda" else "cpu")
    print(f"Using device: {device}")
    print(f"Data root: {TRN_CFG.data_root}")
    print(f"Train oracle: {TRN_CFG.oracle_file}")
    if args.val_oracle_file is not None:
        print(f"Val oracle: {args.val_oracle_file.expanduser().resolve()}")
    print(f"Checkpoint dir: {TRN_CFG.checkpoint_dir}")

    clip_target_dir = Path(TRN_CFG.data_root) / "clip_targets"
    if not args.skip_pretrain:
        if not clip_target_dir.exists() or not any(clip_target_dir.glob("*.h5")):
            print("No CLIP target cache found; precomputing targets...")
            pretrain_mod.precompute_clip_targets(TRN_CFG.data_root, device=str(device))
        else:
            print(f"Found CLIP target cache: {clip_target_dir}")

        pretrain_loader = make_pretrain_loader(
            data_root=TRN_CFG.data_root,
            batch_size=TRN_CFG.pretrain_batch_size,
            num_workers=TRN_CFG.num_workers,
        )
        encoder = CDEncoder()
        encoder = pretrain_mod.train_visual_alignment(encoder, pretrain_loader, cfg=TRN_CFG, device=str(device))
        encoder = pretrain_mod.train_motion_alignment(encoder, pretrain_loader, cfg=TRN_CFG, device=str(device))
    else:
        encoder = CDEncoder()
        if args.encoder_checkpoint is None:
            raise ValueError("--skip-pretrain requires --encoder-checkpoint")
        ckpt = torch.load(args.encoder_checkpoint, map_location=device, weights_only=True)
        encoder.load_state_dict(ckpt.get("model_state", ckpt.get("encoder_state")))
        print(f"Loaded encoder checkpoint: {args.encoder_checkpoint}")

    router = CDQALERouter()
    if args.val_oracle_file is not None:
        # Official split mode: use the complete training oracle for training and
        # the complete official validation oracle for validation.
        train_loader = make_router_loader(
            TRN_CFG.oracle_file,
            TRN_CFG.data_root,
            split="all",
            num_workers=TRN_CFG.num_workers,
            shuffle=True,
        )
        val_loader = make_router_loader(
            str(args.val_oracle_file.expanduser().resolve()),
            TRN_CFG.data_root,
            split="all",
            num_workers=TRN_CFG.num_workers,
            shuffle=False,
        )
    else:
        # Backward-compatible smoke mode: split one oracle file 90/10.
        train_loader = make_router_loader(TRN_CFG.oracle_file, TRN_CFG.data_root, split="train", num_workers=TRN_CFG.num_workers)
        val_loader = make_router_loader(TRN_CFG.oracle_file, TRN_CFG.data_root, split="val", num_workers=TRN_CFG.num_workers)    
    encoder, router = router_mod.train_router(encoder, router, train_loader, val_loader, cfg=TRN_CFG, device=str(device))

    best = Path(TRN_CFG.checkpoint_dir) / "router_best.pt"
    infer = Path(TRN_CFG.checkpoint_dir) / "router_best_infer.pt"
    if best.exists():
        ckpt = torch.load(best, map_location="cpu", weights_only=True)
        # Keep only states needed by inference/evaluation; avoids serialized CLIP internals if present.
        torch.save(
            {
                "epoch": ckpt.get("epoch"),
                "encoder_state": ckpt["encoder_state"],
                "router_state": ckpt["router_state"],
                "recall@20%": ckpt.get("recall@20%"),
                "recall_metrics": ckpt.get("recall_metrics", {}),
            },
            infer,
        )
        print(f"Saved inference-friendly checkpoint: {infer}")


if __name__ == "__main__":
    main()