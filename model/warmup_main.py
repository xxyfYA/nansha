"""Training entrypoint for Geo-FNO warmup model.

Warmup task: 24h boundary forcing + topography → h(t+24) initial field
for a downstream autoregressive forecast model.

Single GPU:
    python model/warmup_main.py

Multi-GPU DDP:
    torchrun --nproc_per_node=4 model/warmup_main.py

Before running, build split manifests:
    python scripts/build_manifest.py data/train --bundle_size_warn 24
    python scripts/build_manifest.py data/val --bundle_size_warn 24
    python scripts/build_manifest.py data/test --bundle_size_warn 24
"""
from __future__ import annotations

import os
import platform
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    FileChunkedDistributedSampler,
    MultiWarmupDataset,
    load_static_coords,
)
from model import GeoFNO2d
from scheduler import build_scheduler
from temporal_utils import (
    build_warmup_checkpoint_name,
    build_warmup_run_suffix,
    channels_suffix,
    input_channels_for_warmup,
    output_channels_for_bundle,
    parse_channels,
    validate_warmup_params,
)
from warmup_train import train_warmup


# ===================== CONFIG =====================
CONFIG = {
    "train_dir": "data/train",
    "val_dir": "data/val",
    "test_dir": "data/test",
    "coords_path": "data/coordinates.mat",
    "norm_path": "data/normalization.mat",
    "tb_dir": "runs",

    "seed": 42,
    "warmup_steps": 24,

    "batch_size": 16,
    "num_workers": 4,
    "lru_files_per_worker": 2,

    "modes": 24,
    "width": 96,
    "s1": 64,
    "s2": 64,
    "num_fno_layers": 3,
    "fc1_hidden": 256,

    "num_epochs": 200,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "warmup_ratio": 0.05,
    "min_lr_ratio": 0.01,
    "grad_clip": 1.0,
    "accum_steps": 1,
    "loss_type": "rel_l2",
    "ema_decay": 0.999,

    "channels": "h",
}
# ==================================================


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def init_distributed() -> dict:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requires CUDA, but CUDA is unavailable")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
    else:
        rank = 0
        local_rank = 0
    return {
        "distributed": distributed,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "is_rank0": rank == 0,
    }


def cleanup_distributed(dist_ctx: dict):
    if dist_ctx.get("distributed", False) and dist.is_initialized():
        dist.destroy_process_group()


def get_device(dist_ctx: dict) -> torch.device:
    if dist_ctx["distributed"]:
        return torch.device("cuda", dist_ctx["local_rank"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def per_device_batch_size(global_batch_size: int, dist_ctx: dict) -> int:
    world_size = dist_ctx["world_size"]
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"CONFIG['batch_size']={global_batch_size} must be divisible by "
            f"world_size={world_size}"
        )
    return global_batch_size // world_size


def rank0_print(dist_ctx: dict, *args, **kwargs):
    if dist_ctx["is_rank0"]:
        print(*args, **kwargs)


def preflight_manifest_files(config: dict) -> None:
    split_dirs = [
        Path(config[split_key])
        for split_key in ("train_dir", "val_dir", "test_dir")
    ]
    missing = [
        split_dir / "manifest.json"
        for split_dir in split_dirs
        if not (split_dir / "manifest.json").exists()
    ]
    if not missing:
        return

    missing_lines = "\n".join(f"  - {path}" for path in missing)
    raise FileNotFoundError(
        "Required manifest file(s) are missing; warmup_main.py does not scan "
        "data directories automatically.\n"
        f"Missing:\n{missing_lines}\n"
        "Build manifests before training, e.g.:\n"
        "  python scripts/build_manifest.py data/train --bundle_size_warn 24"
    )


def main():
    dist_ctx = init_distributed()
    writer = None
    try:
        if CONFIG["accum_steps"] < 1:
            raise ValueError(f"accum_steps must be >= 1, got {CONFIG['accum_steps']}")
        validate_warmup_params(CONFIG["warmup_steps"])
        preflight_manifest_files(CONFIG)
        set_seed(CONFIG["seed"])

        state_channels = parse_channels(CONFIG["channels"])
        num_channels = len(state_channels)
        ch_suffix = channels_suffix(state_channels)
        warmup_steps = CONFIG["warmup_steps"]
        in_channels = input_channels_for_warmup(warmup_steps, num_channels)
        out_channels = output_channels_for_bundle(1, num_channels)  # bundle_size=1
        checkpoint_name = build_warmup_checkpoint_name(warmup_steps)
        run_tag = (
            "GeoFNO_warmup"
            + build_warmup_run_suffix(warmup_steps)
            + ch_suffix
            + "_"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
        )

        device = get_device(dist_ctx)
        rank0_print(
            dist_ctx,
            f"[warmup] device={device}, distributed={dist_ctx['distributed']}, "
            f"world_size={dist_ctx['world_size']}",
        )
        rank0_print(
            dist_ctx,
            f"[warmup] warmup_steps={warmup_steps}, "
            f"in_channels={in_channels}, out_channels={out_channels}",
        )
        rank0_print(
            dist_ctx,
            f"[warmup] channels={CONFIG['channels']!r} -> "
            f"state_channels={state_channels}, num_channels={num_channels}",
        )
        rank0_print(dist_ctx, f"[warmup] checkpoint name: {checkpoint_name}")

        rank0_print(dist_ctx, f"[warmup] loading coords from {CONFIG['coords_path']}")
        coords_2d_cpu, coords_xyz_cpu, btype_oh_cpu = load_static_coords(CONFIG["coords_path"])
        coords_2d_device = coords_2d_cpu.to(device)
        rank0_print(
            dist_ctx,
            f"[warmup] coords_2d shape={tuple(coords_2d_cpu.shape)}, "
            f"coords_xyz shape={tuple(coords_xyz_cpu.shape)}, "
            f"btype_oh shape={tuple(btype_oh_cpu.shape)}",
        )

        rank0_print(dist_ctx, f"[warmup] loading train manifest from {CONFIG['train_dir']}")
        train_dataset = MultiWarmupDataset(
            data_dir=CONFIG["train_dir"],
            warmup_steps=warmup_steps,
            btype_oh=btype_oh_cpu,
            coords_xyz=coords_xyz_cpu,
            state_channels=state_channels,
            lru_files_per_worker=CONFIG["lru_files_per_worker"],
        )
        rank0_print(dist_ctx, f"[warmup] loading val manifest from {CONFIG['val_dir']}")
        val_dataset = MultiWarmupDataset(
            data_dir=CONFIG["val_dir"],
            warmup_steps=warmup_steps,
            btype_oh=btype_oh_cpu,
            coords_xyz=coords_xyz_cpu,
            state_channels=state_channels,
            lru_files_per_worker=CONFIG["lru_files_per_worker"],
        )
        rank0_print(
            dist_ctx,
            f"[warmup] train samples={len(train_dataset)}, val samples={len(val_dataset)}",
        )
        rank0_print(dist_ctx, f"[warmup] nodes per sample={train_dataset.num_nodes}")

        batch_size = per_device_batch_size(CONFIG["batch_size"], dist_ctx)
        train_sampler = FileChunkedDistributedSampler(
            train_dataset,
            num_replicas=dist_ctx["world_size"],
            rank=dist_ctx["rank"],
            shuffle=True,
            seed=CONFIG["seed"],
            drop_last=True,
        )
        val_sampler = FileChunkedDistributedSampler(
            val_dataset,
            num_replicas=dist_ctx["world_size"],
            rank=dist_ctx["rank"],
            shuffle=False,
            seed=CONFIG["seed"],
            drop_last=False,
            pad_to_equal_length=False,
        )

        loader_kwargs = {"num_workers": CONFIG["num_workers"], "pin_memory": True}
        if CONFIG["num_workers"] > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=2)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            drop_last=True,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            drop_last=False,
            **loader_kwargs,
        )

        model = GeoFNO2d(
            modes1=CONFIG["modes"],
            modes2=CONFIG["modes"],
            width=CONFIG["width"],
            in_channels=in_channels,
            out_channels=out_channels,
            s1=CONFIG["s1"],
            s2=CONFIG["s2"],
            num_fno_layers=CONFIG["num_fno_layers"],
            num_channels=num_channels,
            fc1_hidden=CONFIG["fc1_hidden"],
        ).to(device)
        rank0_print(
            dist_ctx,
            f"[warmup] model params={sum(p.numel() for p in model.parameters()):,}",
        )

        if dist_ctx["distributed"]:
            model = DDP(model, device_ids=[dist_ctx["local_rank"]], broadcast_buffers=False)

        optimizer = optim.AdamW(
            model.parameters(),
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
        )
        optimizer_steps_per_epoch = len(train_loader) // CONFIG["accum_steps"]
        if optimizer_steps_per_epoch < 1:
            raise ValueError(
                f"accum_steps={CONFIG['accum_steps']} too large for "
                f"steps_per_epoch={len(train_loader)}"
            )
        scheduler = build_scheduler(
            optimizer,
            num_epochs=CONFIG["num_epochs"],
            optimizer_steps_per_epoch=optimizer_steps_per_epoch,
            warmup_ratio=CONFIG["warmup_ratio"],
            min_lr_ratio=CONFIG["min_lr_ratio"],
        )
        total_steps = CONFIG["num_epochs"] * optimizer_steps_per_epoch
        warmup_lr_steps = int(CONFIG["warmup_ratio"] * total_steps)
        rank0_print(
            dist_ctx,
            f"[warmup] Cosine: total_steps={total_steps}, warmup_steps={warmup_lr_steps}, "
            f"min_lr={CONFIG['lr'] * CONFIG['min_lr_ratio']:.2e}",
        )

        if dist_ctx["is_rank0"]:
            tb_run_dir = os.path.join(CONFIG["tb_dir"], run_tag)
            os.makedirs(tb_run_dir, exist_ok=True)
            writer = SummaryWriter(log_dir=tb_run_dir)
            rank0_print(dist_ctx, f"[warmup] tensorboard log dir={tb_run_dir}")

            config_md = "### Warmup Training Configuration\n| Parameter | Value |\n|---|---|\n"
            for key, value in CONFIG.items():
                config_md += f"| {key} | {value} |\n"
            config_md += f"| in_channels (derived) | {in_channels} |\n"
            config_md += f"| out_channels (derived) | {out_channels} |\n"
            config_md += f"| bundle_size | 1 |\n"
            config_md += "\n### System\n| Parameter | Value |\n|---|---|\n"
            config_md += f"| OS | {platform.system()} {platform.release()} |\n"
            config_md += f"| CPU Cores | {os.cpu_count()} |\n"
            config_md += f"| World Size | {dist_ctx['world_size']} |\n"
            try:
                config_md += f"| GPU | {torch.cuda.get_device_name(0)} |\n"
            except Exception:
                pass
            writer.add_text("config/all", config_md, 0)

        train_warmup(
            model=model,
            train_loader=train_loader,
            test_loader=val_loader,
            num_epochs=CONFIG["num_epochs"],
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            coords_2d_device=coords_2d_device,
            writer=writer,
            num_channels=num_channels,
            grad_clip=CONFIG["grad_clip"],
            loss_type=CONFIG["loss_type"],
            ema_decay=CONFIG.get("ema_decay"),
            checkpoint_path=checkpoint_name,
            train_sampler=train_sampler,
            dist_ctx=dist_ctx,
            accum_steps=CONFIG["accum_steps"],
        )

        rank0_print(dist_ctx, "[warmup] done.")

    finally:
        if writer is not None:
            writer.close()
        cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
