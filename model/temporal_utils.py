"""Bundle-only temporal helpers for Geo-FNO storm-surge model.

Provides:
- channel-subset utilities (parse_channels, channels_suffix)
- per-bundle input/output channel counts parameterized by num_channels
- checkpoint / run-tag naming with optional channel suffix
"""
from dataclasses import dataclass


CHANNEL_ORDER = ("u", "v", "h")
CHANNEL_TO_INDEX = {"u": 0, "v": 1, "h": 2}
VALID_CHANNEL_INDEX_SETS = (
    (0,),
    (1,),
    (2,),
    (0, 1),
    (0, 2),
    (1, 2),
    (0, 1, 2),
)


@dataclass(frozen=True)
class TemporalConfig:
    bundle_size: int = 1
    num_channels: int = 3

    def __post_init__(self):
        validate_temporal_params(self.bundle_size)
        if self.num_channels < 1 or self.num_channels > 3:
            raise ValueError(f"num_channels must be in [1, 3], got {self.num_channels}")

    @property
    def required_future_steps(self) -> int:
        return self.bundle_size

    @property
    def input_channels(self) -> int:
        return input_channels_for_bundle(self.bundle_size, self.num_channels)

    @property
    def out_channels(self) -> int:
        return output_channels_for_bundle(self.bundle_size, self.num_channels)


def validate_temporal_params(bundle_size: int) -> None:
    if bundle_size < 1:
        raise ValueError(f"bundle_size must be >= 1, got {bundle_size}")


def num_temporal_samples(num_time: int, bundle_size: int) -> int:
    validate_temporal_params(bundle_size)
    num_samples = num_time - bundle_size
    if num_samples <= 0:
        raise ValueError(
            f"not enough time steps: num_time={num_time}, "
            f"bundle_size={bundle_size}, required_future_steps={bundle_size}"
        )
    return num_samples


def parse_channels(spec: str) -> tuple[int, ...]:
    """Parse a channel-spec string into an ordered tuple of indices.

    "h" -> (2,); "uvh" -> (0,1,2); "vh" / "hv" -> (1,2). Case-insensitive,
    deduplicates, and returns indices sorted ascending so downstream code can
    rely on (u<v<h) order.
    """
    s = spec.lower().strip()
    if not s:
        raise ValueError("channels spec is empty")
    seen: list[int] = []
    for ch in s:
        if ch not in CHANNEL_TO_INDEX:
            raise ValueError(f"unknown channel {ch!r}; allowed: u, v, h")
        idx = CHANNEL_TO_INDEX[ch]
        if idx not in seen:
            seen.append(idx)
    return tuple(sorted(seen))


def channels_suffix(indices: tuple[int, ...]) -> str:
    """Return the checkpoint/run suffix for a normalized channel-index tuple.

    The full `(0, 1, 2)` uvh set returns an empty suffix for backward
    compatibility. Subsets return `_ch` followed by channel names, for example
    `(2,) -> "_chh"` and `(0, 1) -> "_chuv"`.
    """
    if indices not in VALID_CHANNEL_INDEX_SETS:
        raise ValueError(f"channel indices must be a normalized u/v/h subset, got {indices}")
    if indices == (0, 1, 2):
        return ""
    return "_ch" + "".join(CHANNEL_ORDER[i] for i in indices)


def input_channels_for_bundle(bundle_size: int, num_channels: int = 3) -> int:
    """C_in = K + 3*(S+1) + 2*(S+1) + 3 = K + 5*S + 8."""
    validate_temporal_params(bundle_size)
    if num_channels < 1 or num_channels > 3:
        raise ValueError(f"num_channels must be in [1, 3], got {num_channels}")
    return num_channels + 5 * bundle_size + 8


def output_channels_for_bundle(bundle_size: int, num_channels: int = 3) -> int:
    """C_out = K * S residual states."""
    validate_temporal_params(bundle_size)
    if num_channels < 1 or num_channels > 3:
        raise ValueError(f"num_channels must be in [1, 3], got {num_channels}")
    return num_channels * bundle_size


def build_checkpoint_name(bundle_size: int, channels_suffix: str = "") -> str:
    validate_temporal_params(bundle_size)
    if bundle_size == 1:
        return f"best_geofno{channels_suffix}.pt"
    return f"best_geofno_b{bundle_size}{channels_suffix}.pt"


def build_run_suffix(bundle_size: int, channels_suffix: str = "") -> str:
    validate_temporal_params(bundle_size)
    if bundle_size == 1:
        return channels_suffix
    return f"_b{bundle_size}{channels_suffix}"


# ── warmup helpers ──────────────────────────────────────────────

def validate_warmup_params(warmup_steps: int) -> None:
    if warmup_steps < 1:
        raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps}")


def num_warmup_samples(num_time: int, warmup_steps: int) -> int:
    validate_warmup_params(warmup_steps)
    n = num_time - warmup_steps
    if n <= 0:
        raise ValueError(
            f"not enough time steps for warmup: num_time={num_time}, "
            f"warmup_steps={warmup_steps}"
        )
    return n


def input_channels_for_warmup(warmup_steps: int, num_channels: int = 1) -> int:
    """C_in = K + 3*W + 2*W + 3(xyz) + 3(btype) = K + 5*W + 6."""
    validate_warmup_params(warmup_steps)
    if num_channels < 1 or num_channels > 3:
        raise ValueError(f"num_channels must be in [1, 3], got {num_channels}")
    return num_channels + 5 * warmup_steps + 6


def build_warmup_checkpoint_name(warmup_steps: int) -> str:
    validate_warmup_params(warmup_steps)
    return f"best_warmup_w{warmup_steps}.pt"


def build_warmup_run_suffix(warmup_steps: int) -> str:
    validate_warmup_params(warmup_steps)
    return f"_w{warmup_steps}"
