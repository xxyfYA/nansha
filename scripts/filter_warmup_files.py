#!/usr/bin/env python
"""Filter .pt files by warmup eligibility using id.xlsx.

Reads id.xlsx, extracts IDs where column R (time steps) >= warmup_steps,
then for each split directory, removes .pt files whose IDs are NOT in the
valid set and reports what was kept/removed.

Usage:
    python scripts/filter_warmup_files.py --data_dir /root/autodl-tmp/data --warmup_steps 24
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Filter .pt files by warmup-eligible IDs from id.xlsx."
    )
    parser.add_argument("--data_dir", type=Path, required=True,
                        help="Path containing id.xlsx and train/val/test subdirs.")
    parser.add_argument("--warmup_steps", type=int, default=24,
                        help="Minimum time steps required (default: 24).")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print what would be done without actually deleting.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        help="Subdirectories to filter (default: train val test).")
    return parser.parse_args()


def get_valid_ids(xlsx_path: Path, warmup_steps: int) -> set[str]:
    """Read id.xlsx and return IDs where R column >= warmup_steps."""
    if not xlsx_path.exists():
        sys.exit(f"Error: {xlsx_path} not found.")

    df = pd.read_excel(xlsx_path)
    # Column B = ID, Column R = time steps (0-indexed: B=1, R=17)
    col_b = df.columns[1]   # B列 = index 1
    col_r = df.columns[17]  # R列 = index 17

    print(f"[filter] Reading columns: ID='{col_b}', steps='{col_r}'")
    print(f"[filter] Total rows in Excel: {len(df)}")

    # Filter rows where R >= warmup_steps
    df_valid = df[df[col_r] >= warmup_steps]
    ids = set(str(v) for v in df_valid[col_b].dropna().unique())
    print(f"[filter] Valid IDs (steps >= {warmup_steps}): {len(ids)}")
    return ids


def filter_split(split_dir: Path, valid_ids: set[str], dry_run: bool):
    """Remove .pt files whose filename does not contain any valid ID."""
    pt_files = sorted(
        p for p in split_dir.glob("*.pt") if not p.name.startswith("._")
    )
    if not pt_files:
        print(f"  [{split_dir.name}] no .pt files found, skipping")
        return

    kept = []
    removed = []
    for path in pt_files:
        name = path.stem  # filename without .pt extension
        if any(uid in name for uid in valid_ids):
            kept.append(path.name)
        else:
            removed.append(path.name)
            if not dry_run:
                path.unlink()

    print(f"  [{split_dir.name}] kept={len(kept)}, removed={len(removed)}")
    if removed:
        samples = ", ".join(removed[:5])
        if len(removed) > 5:
            samples += f" ... ({len(removed) - 5} more)"
        print(f"    removed: {samples}")


def main():
    args = parse_args()
    data_dir = args.data_dir
    xlsx_path = data_dir / "id.xlsx"
    valid_ids = get_valid_ids(xlsx_path, args.warmup_steps)

    if args.dry_run:
        print("[filter] DRY RUN — no files will be deleted.")

    for split in args.splits:
        split_dir = data_dir / split
        if not split_dir.is_dir():
            print(f"  [{split}] directory missing, skipping")
            continue
        filter_split(split_dir, valid_ids, args.dry_run)

    print("[filter] done.")


if __name__ == "__main__":
    main()
