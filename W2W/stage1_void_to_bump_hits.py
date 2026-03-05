#!/usr/bin/env python3
"""
stage1_void_to_bump_hits.py

Stage 1: Map wafer-level void circles to die-level bump hits using a .bmap file.
Supports single void CSV or a directory of per-layer void CSVs.

Output modes:
  --voids       -> single file (layer=0)
  --voids_dir   -> one merged CSV  +  one CSV per layer (layer_00.csv ... layer_15.csv)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args():
    p = argparse.ArgumentParser(description="Stage 1: Void -> bump hit mapping")
    p.add_argument("--config", required=True)
    p.add_argument("--bmap",   required=True)
    p.add_argument("--output", default="void_bump_hits_all_layers.csv",
                   help="Merged output CSV path")
    p.add_argument("--output_dir", default=None,
                   help="Directory for per-layer CSVs (default: same folder as --output)")

    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--voids",     help="single void CSV")
    source.add_argument("--voids_dir", help="directory containing wafer_voids_epoch*_w*.csv")

    p.add_argument("--mode", default="w2w_simulation",
                   choices=["w2w_simulation", "w2w_modeling"])
    return p.parse_args()


def load_config(path, mode):
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return raw.get(mode, raw)


def load_bmap(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                name    = parts[0]
                x       = float(parts[2])
                y       = float(parts[3])
                net_top = parts[4]
                net_bot = parts[5] if len(parts) > 5 else net_top
            except Exception:
                continue
            net = net_top if net_top else net_bot
            rows.append({"bump_name": name, "x_um": x, "y_um": y,
                         "net": net, "net_top": net_top, "net_bot": net_bot})
    df = pd.DataFrame(rows)
    print(f"[bmap] loaded bumps: {len(df)}, unique nets: {df['net'].nunique() if len(df) else 0}")
    return df


def generate_die_centers(cfg):
    die_w  = float(cfg["DIE_W_um"])
    die_l  = float(cfg["DIE_L_um"])
    dice_w = float(cfg.get("dice_width", 100))
    waf_r  = float(cfg["WAF_R_um"])

    step_x = die_w + dice_w
    step_y = die_l + dice_w
    nx = int(waf_r / step_x) + 2
    ny = int(waf_r / step_y) + 2

    centers = []
    idx = 0
    for i in range(-nx, nx + 1):
        for j in range(-ny, ny + 1):
            cx, cy = i * step_x, j * step_y
            if cx * cx + cy * cy < waf_r * waf_r:
                centers.append({"die_idx": idx, "die_ix": i, "die_iy": j,
                                 "cx": cx, "cy": cy})
                idx += 1

    df = pd.DataFrame(centers)
    print(f"[wafer] dies: {len(df)}, step_x={step_x} um, step_y={step_y} um")
    return df


def run_hit_test(voids, bumps, dies, cfg):
    die_w  = float(cfg["DIE_W_um"])
    die_l  = float(cfg["DIE_L_um"])
    half_w = die_w / 2.0
    half_l = die_l / 2.0

    bump_xy = bumps[["x_um", "y_um"]].to_numpy(dtype=float)
    die_xy  = dies[["cx", "cy"]].to_numpy(dtype=float)

    out = []
    for _, v in voids.iterrows():
        void_id = int(v["Void_ID"])
        vx, vy, vr = float(v["X_um"]), float(v["Y_um"]), float(v["Radius_um"])

        dcx  = die_xy[:, 0] - vx
        dcy  = die_xy[:, 1] - vy
        cand = (np.abs(dcx) < (half_w + vr)) & (np.abs(dcy) < (half_l + vr))

        for di in np.where(cand)[0]:
            d  = dies.iloc[di]
            cx, cy = float(d["cx"]), float(d["cy"])

            dx  = bump_xy[:, 0] - (vx - cx)
            dy  = bump_xy[:, 1] - (vy - cy)
            hit = (dx * dx + dy * dy) <= (vr * vr)

            for bi in np.where(hit)[0]:
                b = bumps.iloc[bi]
                out.append({
                    "void_id":       void_id,
                    "void_x_um":     vx,
                    "void_y_um":     vy,
                    "void_r_um":     vr,
                    "die_idx":       int(d["die_idx"]),
                    "die_ix":        int(d["die_ix"]),
                    "die_iy":        int(d["die_iy"]),
                    "die_cx_um":     cx,
                    "die_cy_um":     cy,
                    "bump_name":     b["bump_name"],
                    "bump_x_die_um": float(b["x_um"]),
                    "bump_y_die_um": float(b["y_um"]),
                    "net":           b["net"],
                    "net_top":       b["net_top"],
                    "net_bot":       b["net_bot"],
                })
    return pd.DataFrame(out)


def collect_void_files(voids_dir):
    pattern = re.compile(r"wafer_voids_epoch(\d+)_w(\d+)\.csv")
    files = []
    for f in Path(voids_dir).glob("wafer_voids_epoch*_w*.csv"):
        m = pattern.match(f.name)
        if m:
            files.append((int(m.group(1)), int(m.group(2)), f))

    files.sort(key=lambda x: (x[0], x[1]))
    result = [(i, f[2]) for i, f in enumerate(files)]

    print(f"[voids_dir] found {len(result)} void CSV files:")
    for layer_idx, path in result:
        print(f"  layer {layer_idx:>2d} <- {path.name}")
    return result


def save_layer(hits_with_layer: pd.DataFrame, layer_idx: int, out_dir: Path):
    """Save a single layer's hits to its own CSV."""
    fname = out_dir / f"layer_{layer_idx:02d}_hits.csv"
    hits_with_layer.to_csv(fname, index=False, encoding="utf-8")
    return fname


def main():
    args = parse_args()
    cfg   = load_config(args.config, args.mode)
    bumps = load_bmap(args.bmap)
    if len(bumps) == 0:
        raise RuntimeError("No bumps loaded from .bmap.")

    dies = generate_die_centers(cfg)
    required_cols = {"Void_ID", "X_um", "Y_um", "Radius_um"}

    # Resolve output paths
    merged_path = Path(args.output)
    merged_path.parent.mkdir(parents=True, exist_ok=True)

    # Per-layer output directory: --output_dir or same folder as merged file
    layer_dir = Path(args.output_dir) if args.output_dir else merged_path.parent / "layers"
    layer_dir.mkdir(parents=True, exist_ok=True)

    # Single file mode 
    if args.voids:
        voids = pd.read_csv(args.voids)
        if not required_cols.issubset(voids.columns):
            raise RuntimeError(f"Void CSV must contain: {sorted(required_cols)}")
        hits = run_hit_test(voids, bumps, dies, cfg)
        hits.insert(0, "layer", 0)

        hits.to_csv(merged_path, index=False, encoding="utf-8")
        save_layer(hits, 0, layer_dir)

        print(f"[output] {len(hits)} hits -> {merged_path}")
        print(f"[output] per-layer -> {layer_dir / 'layer_00_hits.csv'}")

    # Directory mode 
    else:
        void_files = collect_void_files(args.voids_dir)
        if not void_files:
            raise RuntimeError(f"No wafer_voids_epoch*_w*.csv found in {args.voids_dir}")

        all_parts = []
        for layer_idx, csv_path in void_files:
            voids = pd.read_csv(csv_path)
            if not required_cols.issubset(voids.columns):
                print(f"  [skip] {csv_path.name}: missing columns")
                continue

            hits = run_hit_test(voids, bumps, dies, cfg)
            hits.insert(0, "layer", layer_idx)

            #  Per-layer file 
            per_layer_path = save_layer(hits, layer_idx, layer_dir)

            if len(hits) == 0:
                print(f"  layer {layer_idx:>2d}: 0 hits  -> {per_layer_path.name}")
                continue

            all_parts.append(hits)
            print(f"  layer {layer_idx:>2d}: {len(hits):>6d} hits, "
                  f"{hits['net'].nunique():>3d} unique nets "
                  f"-> {per_layer_path.name}")

        all_hits = pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()

        #  Merged file 
        all_hits.to_csv(merged_path, index=False, encoding="utf-8")

        print(f"\n[merged]  total hits : {len(all_hits):>7d} -> {merged_path}")
        print(f"[merged]  layers     : {all_hits['layer'].nunique() if len(all_hits) else 0}")
        print(f"[merged]  unique dies: {all_hits['die_idx'].nunique() if len(all_hits) else 0}")
        print(f"[layers]  per-layer CSVs -> {layer_dir}/")
        if len(all_hits) > 0:
            print("[merged] top nets:")
            print(all_hits["net"].value_counts().head(20).to_string())


if __name__ == "__main__":
    main()
