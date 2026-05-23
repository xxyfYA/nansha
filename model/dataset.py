"""Storm-surge lazy-loading dataset for Geo-FNO training.

Layout per node, in input feature vector (S = bundle_size):

    selected state columns             # K state channels
    [P, Wx, Wy] @ t, t+1, ..., t+S     # 3*(S+1) storm window
    [h_bdy, q_bdy] @ t, t+1, ..., t+S  # 2*(S+1) inner window
    [type_none, type_wl, type_flux]    # 3 boundary type one-hot

Total C_in = K + 5*(S+1) + 3 = K + 5*S + 8.
"""
from __future__ import annotations

import json
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset, Sampler


REQUIRED_PT_KEYS = ("graph", "storm_boundary", "inner_boundary")


def load_static_coords(coords_path):
    """Load static node coordinates and boundary types.

    Returns:
        coords_2d: (N, 2) float32, min/max-normalized to [0, 1] per axis (for IPHI).
        coords_xyz: (N, 3) float32, min/max-normalized to [0, 1] per axis (for features).
        btype_oh: (N, 3) float32 one-hot for boundary values 0, 1, 2.

    Shared memory is attempted for DataLoader worker reuse. In restricted
    environments where PyTorch shared memory is unavailable, a RuntimeWarning is
    emitted and ordinary CPU tensors are returned.
    """
    coords_path = Path(coords_path)
    mat = scipy.io.loadmat(coords_path)
    if "coordinates" not in mat or "boundary" not in mat:
        keys = [key for key in mat.keys() if not key.startswith("__")]
        raise KeyError(f"{coords_path}: missing 'coordinates' or 'boundary'; got {keys}")

    coords = np.asarray(mat["coordinates"])
    if coords.ndim != 2 or coords.shape[1] < 3:
        raise ValueError(f"{coords_path}: coordinates must be (N,>=3), got {coords.shape}")

    # xyz for feature input — normalize all 3 axes independently
    coords_xyz = coords[:, :3].astype(np.float32, copy=False)
    xyz_min = coords_xyz.min(axis=0)
    xyz_max = coords_xyz.max(axis=0)
    xyz_span = np.maximum(xyz_max - xyz_min, np.float32(1e-8))
    coords_xyz_norm = (coords_xyz - xyz_min) / xyz_span

    # xy for IPHI
    coords_2d = coords[:, :2].astype(np.float32, copy=False)
    cmin = coords_2d.min(axis=0)
    cmax = coords_2d.max(axis=0)
    span = np.maximum(cmax - cmin, np.float32(1e-8))
    coords_2d_norm = (coords_2d - cmin) / span

    boundary = np.asarray(mat["boundary"]).astype(np.int64, copy=False).reshape(-1)
    if boundary.shape[0] != coords.shape[0]:
        raise ValueError(
            f"{coords_path}: boundary N={boundary.shape[0]} != coordinates N={coords.shape[0]}"
        )
    invalid = np.setdiff1d(np.unique(boundary), np.array([0, 1, 2], dtype=np.int64))
    if invalid.size:
        raise ValueError(
            f"{coords_path}: boundary values must be in {{0,1,2}}, got {invalid.tolist()}"
        )

    btype_oh = np.eye(3, dtype=np.float32)[boundary]

    def _to_shared(t):
        try:
            t.share_memory_()
            return t
        except (RuntimeError, OSError) as exc:
            warnings.warn(
                f"{coords_path}: shared memory unavailable; returning ordinary CPU tensors ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            return t.clone()

    coords_2d_t = _to_shared(torch.from_numpy(np.ascontiguousarray(coords_2d_norm)).float())
    coords_xyz_t = _to_shared(torch.from_numpy(np.ascontiguousarray(coords_xyz_norm)).float())
    btype_t = _to_shared(torch.from_numpy(np.ascontiguousarray(btype_oh)).float())
    return coords_2d_t, coords_xyz_t, btype_t


def _load_pt(path) -> dict[str, torch.Tensor]:
    """Load and validate one storm event .pt file."""
    path = Path(path)
    data = torch.load(path, map_location="cpu", weights_only=False)
    for key in REQUIRED_PT_KEYS:
        if key not in data:
            raise KeyError(f"{path}: missing key {key!r}; got {list(data.keys())}")

    graph = data["graph"].float()
    storm = data["storm_boundary"].float()
    inner = data["inner_boundary"].float()

    if graph.dim() != 3 or graph.size(-1) != 3:
        raise ValueError(f"{path}: graph must be (T,N,3), got {tuple(graph.shape)}")
    if storm.shape != graph.shape:
        raise ValueError(
            f"{path}: storm_boundary {tuple(storm.shape)} != graph {tuple(graph.shape)}"
        )
    if (
        inner.dim() != 3
        or inner.size(0) != graph.size(0)
        or inner.size(1) != graph.size(1)
        or inner.size(-1) != 2
    ):
        raise ValueError(
            f"{path}: inner_boundary {tuple(inner.shape)} incompatible with graph "
            f"{tuple(graph.shape)} (expected (T,N,2))"
        )

    return {"graph": graph, "storm": storm, "inner": inner}


def _build_features(
    state_t: torch.Tensor,
    storm_window: torch.Tensor,
    inner_window: torch.Tensor,
    btype_oh: torch.Tensor,
    state_channels: tuple[int, ...] = (0, 1, 2),
) -> torch.Tensor:
    """Build one per-node feature matrix from temporal windows."""
    num_nodes = state_t.size(0)
    state_sub = state_t[..., list(state_channels)]
    storm_flat = storm_window.permute(1, 0, 2).reshape(num_nodes, -1)
    inner_flat = inner_window.permute(1, 0, 2).reshape(num_nodes, -1)
    return torch.cat([state_sub, storm_flat, inner_flat, btype_oh], dim=-1).contiguous()


def _validate_state_channels(state_channels: tuple[int, ...]) -> tuple[int, ...]:
    state_channels = tuple(state_channels)
    if not state_channels:
        raise ValueError("state_channels must be non-empty")
    invalid = [channel for channel in state_channels if channel not in (0, 1, 2)]
    if invalid:
        raise ValueError(f"state_channels must contain only 0, 1, 2; got {state_channels}")
    if state_channels != tuple(sorted(set(state_channels))):
        raise ValueError(
            "state_channels must be a normalized ascending unique subset of (0, 1, 2); "
            f"got {state_channels}"
        )
    return state_channels


class StormSurgeDataset(Dataset):
    """Single-file storm-surge dataset with an LRU-backed event cache."""

    def __init__(
        self,
        path,
        bundle_size,
        btype_oh,
        lru_capacity: int = 1,
        state_channels: tuple[int, ...] = (0, 1, 2),
    ):
        from temporal_utils import num_temporal_samples, validate_temporal_params

        validate_temporal_params(bundle_size)
        if lru_capacity < 1:
            raise ValueError(f"lru_capacity must be >= 1, got {lru_capacity}")

        self.path = Path(path)
        self.bundle_size = int(bundle_size)
        self.btype_oh = btype_oh.float()
        self.lru_capacity = int(lru_capacity)
        self.state_channels = _validate_state_channels(state_channels)
        self._cache: OrderedDict[Path, dict[str, torch.Tensor]] = OrderedDict()

        entry = self._get_entry()
        self.T = entry["graph"].size(0)
        self.N = entry["graph"].size(1)
        if self.btype_oh.size(0) != self.N:
            raise ValueError(f"{self.path}: btype_oh N={self.btype_oh.size(0)} != file N={self.N}")
        self._num_samples = num_temporal_samples(self.T, self.bundle_size)

    def __len__(self) -> int:
        return self._num_samples

    def _get_entry(self) -> dict[str, torch.Tensor]:
        if self.path in self._cache:
            self._cache.move_to_end(self.path)
            return self._cache[self.path]
        entry = _load_pt(self.path)
        self._cache[self.path] = entry
        while len(self._cache) > self.lru_capacity:
            self._cache.popitem(last=False)
        return entry

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(idx)

        entry = self._get_entry()
        bundle_size = self.bundle_size
        graph = entry["graph"]
        state_t = graph[idx]
        storm_window = entry["storm"][idx : idx + bundle_size + 1]
        inner_window = entry["inner"][idx : idx + bundle_size + 1]
        target = graph[idx + 1 : idx + bundle_size + 1][
            ..., list(self.state_channels)
        ].contiguous()
        features = _build_features(
            state_t, storm_window, inner_window, self.btype_oh, self.state_channels
        )
        return features, target


class MultiStormSurgeDataset(Dataset):
    """Lazy aggregation over all usable files in one split directory."""

    def __init__(
        self,
        data_dir,
        bundle_size,
        btype_oh,
        lru_files_per_worker: int = 2,
        state_channels: tuple[int, ...] = (0, 1, 2),
    ):
        from temporal_utils import validate_temporal_params

        validate_temporal_params(bundle_size)
        if lru_files_per_worker < 1:
            raise ValueError(f"lru_files_per_worker must be >= 1, got {lru_files_per_worker}")

        self.data_dir = Path(data_dir)
        self.bundle_size = int(bundle_size)
        self.btype_oh = btype_oh.float()
        self.lru_files_per_worker = int(lru_files_per_worker)
        self.state_channels = _validate_state_channels(state_channels)

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found. Run: python scripts/build_manifest.py "
                f"{self.data_dir} --bundle_size_warn {self.bundle_size}"
            )
        manifest = json.loads(manifest_path.read_text())
        if "num_nodes" not in manifest or "files" not in manifest:
            raise KeyError(f"{manifest_path}: manifest must contain 'num_nodes' and 'files'")
        if self.btype_oh.size(0) != int(manifest["num_nodes"]):
            raise ValueError(
                f"btype_oh N={self.btype_oh.size(0)} != manifest num_nodes={manifest['num_nodes']}"
            )

        self.num_nodes = int(manifest["num_nodes"])
        self.files: list[Path] = []
        self.file_T: list[int] = []
        dropped = 0
        for file_entry in manifest["files"]:
            rel_path = file_entry["path"]
            path = Path(rel_path)
            if not path.is_absolute():
                path = self.data_dir / path
            if not path.exists():
                raise FileNotFoundError(
                    f"manifest references missing file {path}; rebuild manifest "
                    f"with: python scripts/build_manifest.py {self.data_dir} "
                    f"--bundle_size_warn {self.bundle_size}"
                )
            T = int(file_entry["T"])
            if T <= self.bundle_size:
                dropped += 1
                continue
            self.files.append(path)
            self.file_T.append(T)

        if dropped:
            print(
                f"[dataset] {self.data_dir.name}: dropped {dropped} files with "
                f"T <= bundle_size={self.bundle_size}"
            )
        if not self.files:
            raise RuntimeError(f"{self.data_dir}: no files survive bundle_size={self.bundle_size} filter")

        self.flat_index: list[tuple[int, int]] = []
        for file_idx, T in enumerate(self.file_T):
            for t in range(T - self.bundle_size):
                self.flat_index.append((file_idx, t))

        self._cache: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.flat_index)

    def _get_entry(self, file_idx: int) -> dict[str, torch.Tensor]:
        if file_idx in self._cache:
            self._cache.move_to_end(file_idx)
            return self._cache[file_idx]

        entry = _load_pt(self.files[file_idx])
        if entry["graph"].size(0) != self.file_T[file_idx]:
            raise ValueError(
                f"{self.files[file_idx]}: manifest T={self.file_T[file_idx]} "
                f"!= file T={entry['graph'].size(0)}"
            )
        if entry["graph"].size(1) != self.num_nodes:
            raise ValueError(
                f"{self.files[file_idx]}: file N={entry['graph'].size(1)} "
                f"!= manifest num_nodes={self.num_nodes}"
            )

        self._cache[file_idx] = entry
        while len(self._cache) > self.lru_files_per_worker:
            self._cache.popitem(last=False)
        return entry

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self.flat_index):
            raise IndexError(idx)

        file_idx, t = self.flat_index[idx]
        entry = self._get_entry(file_idx)
        bundle_size = self.bundle_size
        graph = entry["graph"]
        state_t = graph[t]
        storm_window = entry["storm"][t : t + bundle_size + 1]
        inner_window = entry["inner"][t : t + bundle_size + 1]
        target = graph[t + 1 : t + bundle_size + 1][
            ..., list(self.state_channels)
        ].contiguous()
        features = _build_features(
            state_t, storm_window, inner_window, self.btype_oh, self.state_channels
        )
        return features, target


class FileChunkedDistributedSampler(Sampler[int]):
    """Distributed sampler that assigns whole files to ranks and keeps locality."""

    def __init__(
        self,
        dataset: MultiStormSurgeDataset,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        pad_to_equal_length: bool | None = None,
    ):
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        if pad_to_equal_length is None:
            pad_to_equal_length = not drop_last
        if drop_last and pad_to_equal_length:
            raise ValueError("pad_to_equal_length=True is incompatible with drop_last=True")

        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.pad_to_equal_length = bool(pad_to_equal_length)
        self.epoch = 0

        self._by_file: dict[int, list[int]] = {}
        for flat_idx, (file_idx, _) in enumerate(dataset.flat_index):
            self._by_file.setdefault(file_idx, []).append(flat_idx)

        self._all_files = sorted(self._by_file)
        self._files_by_rank, self._rank_totals = self._build_fixed_assignment()
        self._assignment_error: str | None = None
        needs_equal_nonempty = self.drop_last or self.pad_to_equal_length
        if needs_equal_nonempty and any(total == 0 for total in self._rank_totals):
            self._assignment_error = (
                "FileChunkedDistributedSampler could not assign samples to every rank: "
                f"rank_totals={self._rank_totals}, num_replicas={self.num_replicas}, "
                f"num_files={len(self._all_files)}. Reduce num_replicas or add more usable files."
            )
        if self.drop_last:
            self._target_count = min(self._rank_totals)
        elif self.pad_to_equal_length:
            self._target_count = max(self._rank_totals)
        else:
            self._target_count = self._rank_totals[self.rank]

    def _build_fixed_assignment(self) -> tuple[list[list[int]], list[int]]:
        files_by_rank: list[list[int]] = [[] for _ in range(self.num_replicas)]
        totals = [0 for _ in range(self.num_replicas)]
        files = sorted(
            self._all_files,
            key=lambda file_idx: (-len(self._by_file[file_idx]), file_idx),
        )
        for file_idx in files:
            target_rank = min(range(self.num_replicas), key=lambda rank: (totals[rank], rank))
            files_by_rank[target_rank].append(file_idx)
            totals[target_rank] += len(self._by_file[file_idx])

        return files_by_rank, totals

    def __iter__(self) -> Iterator[int]:
        if self._assignment_error is not None:
            raise RuntimeError(self._assignment_error)

        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        files = list(self._files_by_rank[self.rank])
        if self.shuffle and len(files) > 1:
            order = torch.randperm(len(files), generator=generator).tolist()
            files = [files[i] for i in order]

        indices: list[int] = []
        for file_idx in files:
            samples = list(self._by_file[file_idx])
            if self.shuffle and len(samples) > 1:
                order = torch.randperm(len(samples), generator=generator).tolist()
                samples = [samples[i] for i in order]
            indices.extend(samples)

        target_count = self._target_count
        if len(indices) >= target_count:
            indices = indices[:target_count]
        else:
            if not indices and target_count:
                raise RuntimeError(
                    f"rank {self.rank} has no samples; reduce num_replicas or rebuild manifest"
                )
            extra = target_count - len(indices)
            indices.extend(indices[i % len(indices)] for i in range(extra))

        yield from indices

    def __len__(self) -> int:
        if self._assignment_error is not None:
            raise RuntimeError(self._assignment_error)
        return self._target_count

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


# ── Warmup datasets ─────────────────────────────────────────────

class WarmupDataset(Dataset):
    """Single-file warmup dataset: 24h boundary → h(t+24) initial state."""

    def __init__(
        self,
        path,
        warmup_steps,
        btype_oh,
        coords_xyz,
        state_channels: tuple[int, ...] = (0, 1, 2),
        lru_capacity: int = 1,
    ):
        from temporal_utils import validate_warmup_params

        validate_warmup_params(warmup_steps)
        if lru_capacity < 1:
            raise ValueError(f"lru_capacity must be >= 1, got {lru_capacity}")

        self.path = Path(path)
        self.warmup_steps = int(warmup_steps)
        self.btype_oh = btype_oh.float()
        self.coords_xyz = coords_xyz.float()
        self.state_channels = _validate_state_channels(state_channels)
        self.num_channels = len(state_channels)
        self.lru_capacity = int(lru_capacity)
        self._cache: OrderedDict[Path, dict[str, torch.Tensor]] = OrderedDict()

        entry = self._get_entry()
        self.T = entry["graph"].size(0)
        self.N = entry["graph"].size(1)
        if self.btype_oh.size(0) != self.N:
            raise ValueError(f"{self.path}: btype_oh N={self.btype_oh.size(0)} != file N={self.N}")
        if self.coords_xyz.size(0) != self.N:
            raise ValueError(f"{self.path}: coords_xyz N={self.coords_xyz.size(0)} != file N={self.N}")
        from temporal_utils import num_warmup_samples
        self._num_samples = num_warmup_samples(self.T, self.warmup_steps)

    def __len__(self) -> int:
        return self._num_samples

    def _get_entry(self) -> dict[str, torch.Tensor]:
        if self.path in self._cache:
            self._cache.move_to_end(self.path)
            return self._cache[self.path]
        entry = _load_pt(self.path)
        self._cache[self.path] = entry
        while len(self._cache) > self.lru_capacity:
            self._cache.popitem(last=False)
        return entry

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(idx)

        entry = self._get_entry()
        W = self.warmup_steps
        graph = entry["graph"]
        num_nodes = self.N

        state_zero = torch.zeros(num_nodes, self.num_channels)
        storm_window = entry["storm"][idx : idx + W]
        inner_window = entry["inner"][idx : idx + W]
        target = graph[idx + W][..., list(self.state_channels)].contiguous()

        storm_flat = storm_window.permute(1, 0, 2).reshape(num_nodes, -1)
        inner_flat = inner_window.permute(1, 0, 2).reshape(num_nodes, -1)
        features = torch.cat(
            [state_zero, storm_flat, inner_flat, self.coords_xyz, self.btype_oh],
            dim=-1,
        ).contiguous()
        return features, target


class MultiWarmupDataset(Dataset):
    """Multi-file warmup dataset aggregating all usable .pt files in a split."""

    def __init__(
        self,
        data_dir,
        warmup_steps,
        btype_oh,
        coords_xyz,
        state_channels: tuple[int, ...] = (0, 1, 2),
        lru_files_per_worker: int = 2,
    ):
        from temporal_utils import validate_warmup_params

        validate_warmup_params(warmup_steps)
        if lru_files_per_worker < 1:
            raise ValueError(f"lru_files_per_worker must be >= 1, got {lru_files_per_worker}")

        self.data_dir = Path(data_dir)
        self.warmup_steps = int(warmup_steps)
        self.btype_oh = btype_oh.float()
        self.coords_xyz = coords_xyz.float()
        self.state_channels = _validate_state_channels(state_channels)
        self.num_channels = len(state_channels)
        self.lru_files_per_worker = int(lru_files_per_worker)

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found. Run: python scripts/build_manifest.py "
                f"{self.data_dir} --bundle_size_warn {self.warmup_steps}"
            )
        manifest = json.loads(manifest_path.read_text())
        if "num_nodes" not in manifest or "files" not in manifest:
            raise KeyError(f"{manifest_path}: manifest must contain 'num_nodes' and 'files'")
        if self.btype_oh.size(0) != int(manifest["num_nodes"]):
            raise ValueError(
                f"btype_oh N={self.btype_oh.size(0)} != manifest num_nodes={manifest['num_nodes']}"
            )
        if self.coords_xyz.size(0) != int(manifest["num_nodes"]):
            raise ValueError(
                f"coords_xyz N={self.coords_xyz.size(0)} != manifest num_nodes={manifest['num_nodes']}"
            )

        self.num_nodes = int(manifest["num_nodes"])
        self.files: list[Path] = []
        self.file_T: list[int] = []
        dropped = 0
        for file_entry in manifest["files"]:
            rel_path = file_entry["path"]
            path = Path(rel_path)
            if not path.is_absolute():
                path = self.data_dir / path
            if not path.exists():
                raise FileNotFoundError(
                    f"manifest references missing file {path}; rebuild manifest "
                    f"with: python scripts/build_manifest.py {self.data_dir} "
                    f"--bundle_size_warn {self.warmup_steps}"
                )
            T = int(file_entry["T"])
            if T <= self.warmup_steps:
                dropped += 1
                continue
            self.files.append(path)
            self.file_T.append(T)

        if dropped:
            print(
                f"[dataset] {self.data_dir.name}: dropped {dropped} files with "
                f"T <= warmup_steps={self.warmup_steps}"
            )
        if not self.files:
            raise RuntimeError(
                f"{self.data_dir}: no files survive warmup_steps={self.warmup_steps} filter"
            )

        self.flat_index: list[tuple[int, int]] = []
        for file_idx, T in enumerate(self.file_T):
            for t in range(T - self.warmup_steps):
                self.flat_index.append((file_idx, t))

        self._cache: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.flat_index)

    def _get_entry(self, file_idx: int) -> dict[str, torch.Tensor]:
        if file_idx in self._cache:
            self._cache.move_to_end(file_idx)
            return self._cache[file_idx]

        entry = _load_pt(self.files[file_idx])
        if entry["graph"].size(0) != self.file_T[file_idx]:
            raise ValueError(
                f"{self.files[file_idx]}: manifest T={self.file_T[file_idx]} "
                f"!= file T={entry['graph'].size(0)}"
            )
        if entry["graph"].size(1) != self.num_nodes:
            raise ValueError(
                f"{self.files[file_idx]}: file N={entry['graph'].size(1)} "
                f"!= manifest num_nodes={self.num_nodes}"
            )

        self._cache[file_idx] = entry
        while len(self._cache) > self.lru_files_per_worker:
            self._cache.popitem(last=False)
        return entry

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self.flat_index):
            raise IndexError(idx)

        file_idx, t = self.flat_index[idx]
        entry = self._get_entry(file_idx)
        W = self.warmup_steps
        graph = entry["graph"]
        num_nodes = self.num_nodes

        state_zero = torch.zeros(num_nodes, self.num_channels)
        storm_window = entry["storm"][t : t + W]
        inner_window = entry["inner"][t : t + W]
        target = graph[t + W][..., list(self.state_channels)].contiguous()

        storm_flat = storm_window.permute(1, 0, 2).reshape(num_nodes, -1)
        inner_flat = inner_window.permute(1, 0, 2).reshape(num_nodes, -1)
        features = torch.cat(
            [state_zero, storm_flat, inner_flat, self.coords_xyz, self.btype_oh],
            dim=-1,
        ).contiguous()
        return features, target
