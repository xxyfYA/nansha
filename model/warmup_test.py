"""Single-step evaluation for warmup model across a test split.

Each .pt file contributes (T - warmup_steps) samples. The model does one
forward pass per sample: 24h boundary + topography → h(t+24). Metrics are
aggregated in both normalized and physical spaces.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io
import torch
from tqdm import tqdm

from dataset import load_static_coords, _load_pt
from main import set_seed
from model import GeoFNO2d
from temporal_utils import (
    CHANNEL_ORDER,
    build_warmup_checkpoint_name,
    channels_suffix,
    input_channels_for_warmup,
    output_channels_for_bundle,
    parse_channels,
    validate_warmup_params,
)


GRAPH_STATS_KEYS = ("graph_mean", "graph_std")
LEGACY_STATS_KEYS = ("u_mean", "u_std", "v_mean", "v_std", "h_mean", "h_std")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate warmup model on a test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--test_dir", type=str, default="data/test")
    parser.add_argument("--coords", type=str, default="data/coordinates.mat")
    parser.add_argument("--norm", type=str, default="data/normalization.mat")
    parser.add_argument("--model", type=str, default=None, help="Checkpoint path.")
    parser.add_argument("--warmup_steps", type=int, default=24)
    parser.add_argument("--channels", type=str, default="h")
    parser.add_argument("--allow_random_weights", action="store_true")
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--s1", type=int, default=64)
    parser.add_argument("--s2", type=int, default=64)
    parser.add_argument("--num_fno_layers", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def load_normalization_stats(stats_path, device, state_channels=(0, 1, 2)):
    path = Path(stats_path)
    if not path.exists():
        raise FileNotFoundError(f"Normalization stats not found: {path}")
    stats = scipy.io.loadmat(path)
    if all(key in stats for key in GRAPH_STATS_KEYS):
        mean_values = np.asarray(stats["graph_mean"], dtype=np.float32).reshape(-1)
        std_values = np.asarray(stats["graph_std"], dtype=np.float32).reshape(-1)
    elif all(key in stats for key in LEGACY_STATS_KEYS):
        mean_values = np.asarray(
            [stats["u_mean"].item(), stats["v_mean"].item(), stats["h_mean"].item()],
            dtype=np.float32,
        )
        std_values = np.asarray(
            [stats["u_std"].item(), stats["v_std"].item(), stats["h_std"].item()],
            dtype=np.float32,
        )
    else:
        raise KeyError(f"{path}: unknown normalization format; keys: {sorted(stats.keys())}")

    mean_full = torch.tensor(mean_values[:3], device=device, dtype=torch.float32).view(1, 1, 3)
    std_full = torch.tensor(std_values[:3], device=device, dtype=torch.float32).view(1, 1, 3)
    channel_indices = list(state_channels)
    mean_sub = mean_full[..., channel_indices]
    std_sub = std_full[..., channel_indices]
    return mean_sub, std_sub, mean_full, std_full


def denormalize(tensor, mean, std):
    return tensor * std + mean


def strip_module_prefix(state_dict):
    if not all(key.startswith("module.") for key in state_dict):
        return state_dict
    return {key[len("module."):]: value for key, value in state_dict.items()}


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def resolve_checkpoint_path(explicit, default_name):
    if explicit is not None:
        if not Path(explicit).exists():
            raise FileNotFoundError(f"Checkpoint not found: {explicit}")
        return explicit
    script_dir = Path(__file__).parent
    candidates = [Path.cwd() / default_name, script_dir.parent / default_name, script_dir / default_name]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        raise FileNotFoundError("Checkpoint not found. Checked: " + ", ".join(str(p) for p in candidates))
    return str(max(existing, key=lambda p: p.stat().st_mtime))


def find_test_files(test_dir):
    return sorted(p for p in Path(test_dir).glob("*.pt") if not p.name.startswith("._"))


def load_checkpoint(model, ckpt_path, device, model_args):
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = strip_module_prefix(extract_state_dict(checkpoint))
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        args_text = ", ".join(f"{k}={v}" for k, v in model_args.items())
        raise RuntimeError(
            f"Failed to load checkpoint {ckpt_path} with args ({args_text}). "
            "Check for architecture or shape mismatch."
        ) from exc


def compute_file_metrics(
    model, file_path, warmup_steps, coords_2d_device, coords_xyz_device,
    btype_oh_device, mean_sub, std_sub, device, state_channels,
):
    """Evaluate all warmup samples for one .pt file."""
    data = _load_pt(file_path)
    graph = data["graph"].float()
    storm = data["storm"].float()
    inner = data["inner"].float()
    num_time = graph.size(0)
    num_samples = num_time - warmup_steps
    num_nodes = graph.size(1)
    num_channels = len(state_channels)

    if num_samples <= 0:
        return None  # file too short

    x_in = coords_2d_device.unsqueeze(0)

    sse_norm = torch.zeros(num_channels)
    sae_norm = torch.zeros(num_channels)
    sse_phys = torch.zeros(num_channels)
    sae_phys = torch.zeros(num_channels)
    rel_l2_norm = 0.0
    rel_l2_phys = 0.0

    with torch.no_grad():
        for t in range(num_samples):
            state_zero = torch.zeros(1, num_nodes, num_channels)
            storm_window = storm[t : t + warmup_steps].unsqueeze(0).to(device)
            inner_window = inner[t : t + warmup_steps].unsqueeze(0).to(device)
            target_norm = graph[t + warmup_steps][..., list(state_channels)].unsqueeze(0).to(device)

            storm_flat = storm_window.permute(0, 2, 1, 3).reshape(1, num_nodes, -1)
            inner_flat = inner_window.permute(0, 2, 1, 3).reshape(1, num_nodes, -1)
            xyz_batch = coords_xyz_device.unsqueeze(0)
            btype_batch = btype_oh_device.unsqueeze(0)
            features = torch.cat(
                [state_zero.to(device), storm_flat, inner_flat, xyz_batch, btype_batch],
                dim=-1,
            ).contiguous()

            pred_block = model(features, x_in)  # (1, 1, N, K)
            pred_norm = pred_block[:, 0]  # (1, N, K)

            # normalized space
            diff_n = pred_norm - target_norm
            sse_norm += (diff_n ** 2).sum(dim=(0, 1)).cpu()
            sae_norm += diff_n.abs().sum(dim=(0, 1)).cpu()
            d_flat = diff_n.reshape(1, -1)
            t_flat = target_norm.reshape(1, -1)
            rel_l2_norm += (
                torch.linalg.vector_norm(d_flat, ord=2, dim=1)
                / torch.linalg.vector_norm(t_flat, ord=2, dim=1).clamp(min=1e-8)
            ).sum().item()

            # physical space
            pred_phys = denormalize(pred_norm, mean_sub, std_sub)
            target_phys = denormalize(target_norm, mean_sub, std_sub)
            diff_p = pred_phys - target_phys
            sse_phys += (diff_p ** 2).sum(dim=(0, 1)).cpu()
            sae_phys += diff_p.abs().sum(dim=(0, 1)).cpu()
            d_flat_p = diff_p.reshape(1, -1)
            t_flat_p = target_phys.reshape(1, -1)
            rel_l2_phys += (
                torch.linalg.vector_norm(d_flat_p, ord=2, dim=1)
                / torch.linalg.vector_norm(t_flat_p, ord=2, dim=1).clamp(min=1e-8)
            ).sum().item()

    total_vals = num_samples * num_nodes
    return {
        "num_samples": num_samples,
        "norm": {
            "mse": (sse_norm / total_vals).tolist(),
            "rmse": (sse_norm / total_vals).sqrt().tolist(),
            "mae": (sae_norm / total_vals).tolist(),
            "rel_l2": rel_l2_norm / num_samples,
        },
        "phys": {
            "mse": (sse_phys / total_vals).tolist(),
            "rmse": (sse_phys / total_vals).sqrt().tolist(),
            "mae": (sae_phys / total_vals).tolist(),
            "rel_l2": rel_l2_phys / num_samples,
        },
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(f"[test] device={device}")

    set_seed(3407)
    validate_warmup_params(args.warmup_steps)
    state_channels = parse_channels(args.channels)
    ch_suffix = channels_suffix(state_channels)
    num_channels = len(state_channels)
    selected_channel_names = tuple(CHANNEL_ORDER[c] for c in state_channels)

    coords_2d_cpu, coords_xyz_cpu, btype_oh_cpu = load_static_coords(args.coords)
    coords_2d_device = coords_2d_cpu.to(device)
    coords_xyz_device = coords_xyz_cpu.to(device)
    btype_oh_device = btype_oh_cpu.to(device)
    num_nodes = coords_2d_cpu.size(0)

    mean_sub, std_sub, mean_full, std_full = load_normalization_stats(
        args.norm, device=device, state_channels=state_channels,
    )

    in_channels = input_channels_for_warmup(args.warmup_steps, num_channels)
    out_channels = output_channels_for_bundle(1, num_channels)
    model_args = {
        "warmup_steps": args.warmup_steps,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "num_channels": num_channels,
        "modes": args.modes,
        "width": args.width,
        "s1": args.s1,
        "s2": args.s2,
        "num_fno_layers": args.num_fno_layers,
    }
    model = GeoFNO2d(
        modes1=args.modes, modes2=args.modes, width=args.width,
        in_channels=in_channels, out_channels=out_channels,
        s1=args.s1, s2=args.s2, num_fno_layers=args.num_fno_layers,
        num_channels=num_channels,
    ).to(device)
    print(f"[test] model params={sum(p.numel() for p in model.parameters()):,}")

    default_ckpt = build_warmup_checkpoint_name(args.warmup_steps)
    try:
        model_path = resolve_checkpoint_path(args.model, default_ckpt)
    except FileNotFoundError:
        if not args.allow_random_weights:
            raise
        model_path = None

    if model_path is not None:
        print(f"[test] loading checkpoint {model_path}")
        load_checkpoint(model, model_path, device, model_args)
    else:
        print("[test] warning: using random weights (--allow_random_weights)")

    model.eval()
    test_files = find_test_files(args.test_dir)
    if not test_files:
        raise FileNotFoundError(f"No .pt files in {args.test_dir}")

    all_results = []
    for path in tqdm(test_files, desc="Test files"):
        res = compute_file_metrics(
            model, path, args.warmup_steps, coords_2d_device, coords_xyz_device,
            btype_oh_device, mean_sub, std_sub, device, state_channels,
        )
        if res is None:
            continue
        all_results.append((path.name, res))

    if not all_results:
        print("[test] no files had enough samples for evaluation.")
        return

    # aggregate across files
    total_samples = sum(r["num_samples"] for _, r in all_results)
    for space in ("norm", "phys"):
        avg_mse = np.mean([r[space]["mse"] for _, r in all_results], axis=0)
        avg_rmse = np.mean([r[space]["rmse"] for _, r in all_results], axis=0)
        avg_mae = np.mean([r[space]["mae"] for _, r in all_results], axis=0)
        avg_rel_l2 = np.mean([r[space]["rel_l2"] for _, r in all_results])

        print(f"\n=== {space} space (over {len(all_results)} files, {total_samples} samples) ===")
        for idx, ch_name in enumerate(selected_channel_names):
            display = "wl" if ch_name == "h" else ch_name
            print(
                f"  {display}: MSE={avg_mse[idx]:.6f}  RMSE={avg_rmse[idx]:.6f}  "
                f"MAE={avg_mae[idx]:.6f}  Rel-L2={avg_rel_l2:.6f}"
            )

        # per-file detail
        print(f"\n  Per-file ({space}):")
        for name, r in all_results:
            vals = " | ".join(
                f"{('wl' if ch_name == 'h' else ch_name)} rmse={r[space]['rmse'][idx]:.6f}"
                for idx, ch_name in enumerate(selected_channel_names)
            )
            print(f"    {name:<50s} n={r['num_samples']:3d}  {vals}")

    print("\n[test] done.")


if __name__ == "__main__":
    main()
