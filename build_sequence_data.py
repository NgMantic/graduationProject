#!/usr/bin/env python3
"""
Build sequence inputs from flattened feature arrays.

This script extracts time-series features like "bg-0:00" and reshapes them
into a fixed-length sequence. It writes flattened sequence arrays so the
current training code can reshape with seq_len.
"""

import argparse
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import numpy.lib.format as fmt


TIME_PATTERN = re.compile(r"^(?P<base>.+)-(?P<time>\d+:\d+)$")


def parse_time_token(token: str) -> int:
    parts = token.split(":")
    if len(parts) != 2:
        raise ValueError(f"Unsupported time token: {token}")
    hours, minutes = parts
    return int(hours) * 60 + int(minutes)


def infer_base_order(feature_names):
    order = []
    seen = set()
    for name in feature_names:
        if not isinstance(name, str):
            continue
        match = TIME_PATTERN.match(name)
        if not match:
            continue
        base = match.group("base")
        if base not in seen:
            seen.add(base)
            order.append(base)
    return order


def build_time_metadata(feature_names):
    base_to_times = defaultdict(set)
    for name in feature_names:
        if not isinstance(name, str):
            continue
        match = TIME_PATTERN.match(name)
        if not match:
            continue
        base = match.group("base")
        time_token = match.group("time")
        base_to_times[base].add(time_token)

    time_tokens = sorted(
        {t for times in base_to_times.values() for t in times},
        key=parse_time_token,
        reverse=True,
    )
    return base_to_times, time_tokens


def resolve_bases(feature_names, requested_bases=None):
    base_to_times, time_tokens = build_time_metadata(feature_names)
    base_order = infer_base_order(feature_names)

    if requested_bases:
        bases = requested_bases
    else:
        bases = [
            base for base in base_order
            if base in base_to_times and len(base_to_times[base]) == len(time_tokens)
        ]

    if not bases:
        raise ValueError("No time-series bases found with full time coverage.")

    return bases, time_tokens, base_to_times


def build_index_matrix(feature_names, bases, time_tokens):
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    indices = np.zeros((len(time_tokens), len(bases)), dtype=np.int64)
    missing = []

    for t_i, time_token in enumerate(time_tokens):
        for b_i, base in enumerate(bases):
            key = f"{base}-{time_token}"
            idx = name_to_idx.get(key)
            if idx is None:
                missing.append(key)
                continue
            indices[t_i, b_i] = idx

    if missing:
        sample = ", ".join(missing[:5])
        raise ValueError(f"Missing features: {sample} (total {len(missing)})")

    return indices


def write_sequence_array(
    input_path,
    output_path,
    indices,
    dtype=np.float32,
    chunk_size=4096,
    save_3d=False,
):
    x = np.load(input_path, mmap_mode="r")
    n_samples = x.shape[0]
    seq_len, step_dim = indices.shape

    out_shape = (n_samples, seq_len * step_dim)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_flat = fmt.open_memmap(output_path, mode="w+", dtype=dtype, shape=out_shape)

    out_3d = None
    if save_3d:
        out_3d_path = output_path.with_name(output_path.stem + "_3d.npy")
        out_3d = fmt.open_memmap(
            out_3d_path, mode="w+", dtype=dtype, shape=(n_samples, seq_len, step_dim)
        )

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        chunk = x[start:end]
        seq = chunk[:, indices]
        if seq.dtype != dtype:
            seq = seq.astype(dtype, copy=False)

        out_flat[start:end] = seq.reshape(end - start, -1)
        if out_3d is not None:
            out_3d[start:end] = seq

    del out_flat
    if out_3d is not None:
        del out_3d


def main():
    parser = argparse.ArgumentParser(
        description="Build flattened sequence arrays from time-series features."
    )
    parser.add_argument("--data-dir", default="./data", help="Data directory")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: data-dir)",
    )
    parser.add_argument(
        "--bases",
        nargs="*",
        default=None,
        help="Optional list of base feature names to include",
    )
    parser.add_argument(
        "--time-order",
        choices=["old-to-new", "new-to-old"],
        default="old-to-new",
        help="Time order for sequence",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float64"],
        help="Output dtype",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4096,
        help="Chunk size for processing",
    )
    parser.add_argument(
        "--save-3d",
        action="store_true",
        help="Also write 3D arrays (n_samples, seq_len, step_dim)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else data_dir
    state_path = data_dir / "preprocessor_state.pkl"

    if not state_path.exists():
        raise FileNotFoundError(f"Missing preprocessor state: {state_path}")

    with open(state_path, "rb") as f:
        state = pickle.load(f)
    feature_names = state.get("feature_names") or []
    if not feature_names:
        raise ValueError("feature_names not found in preprocessor_state.pkl")

    bases, time_tokens, _ = resolve_bases(feature_names, args.bases)
    if args.time_order == "new-to-old":
        time_tokens = list(reversed(time_tokens))

    indices = build_index_matrix(feature_names, bases, time_tokens)
    seq_len = len(time_tokens)
    step_dim = len(bases)

    meta = {
        "seq_len": seq_len,
        "step_dim": step_dim,
        "input_dim": seq_len * step_dim,
        "bases": bases,
        "time_tokens": time_tokens,
        "time_order": args.time_order,
    }
    meta_path = output_dir / "sequence_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    dtype = np.float32 if args.dtype == "float32" else np.float64
    for split in ("train", "val", "test"):
        input_path = data_dir / f"X_{split}.npy"
        if not input_path.exists():
            continue
        output_path = output_dir / f"X_{split}_seq.npy"
        write_sequence_array(
            input_path,
            output_path,
            indices,
            dtype=dtype,
            chunk_size=args.chunk_size,
            save_3d=args.save_3d,
        )


if __name__ == "__main__":
    main()
