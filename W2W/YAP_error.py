#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import os
import re
import argparse
import yaml


def load_config(yaml_path):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def build_die_origins(die_w, die_h, waf_r):
    origins = []
    x_start = -int(waf_r / die_w) * die_w
    y_start = -int(waf_r / die_h) * die_h
    iy = 0
    for oy in np.arange(y_start, waf_r, die_h):
        ix = 0
        for ox in np.arange(x_start, waf_r, die_w):
            corners = [
                (ox,         oy),
                (ox + die_w, oy),
                (ox,         oy + die_h),
                (ox + die_w, oy + die_h),
            ]
            if all(cx**2 + cy**2 <= waf_r**2 for cx, cy in corners):
                origins.append((ix, iy, float(ox), float(oy)))
            ix += 1
        iy += 1
    return origins


def circle_rect_overlap_fraction(cx, cy, r, rx0, ry0, rw, rh):
    x0 = max(cx - r, rx0);  x1 = min(cx + r, rx0 + rw)
    y0 = max(cy - r, ry0);  y1 = min(cy + r, ry0 + rh)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    N = 20
    xs = np.linspace(x0, x1, N)
    ys = np.linspace(y0, y1, N)
    XX, YY = np.meshgrid(xs, ys)
    inside_circle = (XX - cx)**2 + (YY - cy)**2 <= r**2
    inside_rect   = (XX >= rx0) & (XX <= rx0 + rw) & \
                    (YY >= ry0) & (YY <= ry0 + rh)
    overlap_pts   = np.sum(inside_circle & inside_rect)
    rect_pts      = np.sum(inside_rect)
    if rect_pts == 0:
        return 0.0
    return overlap_pts / rect_pts


def scan_void_files(input_dir):
    """
    Scan input_dir for files matching wafer_voids_epoch{N}_w0.csv.
    Returns a list of (epoch_number, filepath) sorted by epoch_number.
    """
    pattern = re.compile(r"wafer_voids_epoch(\d+)_w0\.csv$")
    found = []
    for fname in os.listdir(input_dir):
        m = pattern.match(fname)
        if m:
            epoch_num = int(m.group(1))
            found.append((epoch_num, os.path.join(input_dir, fname)))
    found.sort(key=lambda x: x[0])
    return found


def process_group(group_files, group_idx, n_valid_dies, die_origins,
                  die_id_map, die_w, die_h,
                  ch_gx, ch_gy, bk_gx, bk_gy,
                  ch_w, ch_h, bk_w, bk_h, threshold):
    """
    Process one group of stack_size void map files.
    HBM IDs are offset by group_idx * n_valid_dies to ensure global uniqueness.
    Returns a list of row tuples: (hbm_id, ch_id, layer_id, bk_id, frac, is_fail).
    """
    hbm_id_offset = group_idx * n_valid_dies

    def _wafer_to_die(x_w, y_w):
        for (ix, iy, ox, oy) in die_origins:
            x_d = x_w - ox
            y_d = y_w - oy
            if 0 <= x_d < die_w and 0 <= y_d < die_h:
                hbm_id = die_id_map[(ix, iy)] + hbm_id_offset
                return hbm_id, x_d, y_d
        return None, None, None

    bank_status = {}

    for layer_id, (epoch_num, fpath) in enumerate(group_files):
        if not os.path.exists(fpath):
            print(f"[SKIP] {fpath} not found")
            continue

        df = pd.read_csv(fpath)
        print(f"[Group {group_idx}][Layer {layer_id}] "
              f"epoch={epoch_num}, {len(df)} voids loaded from {os.path.basename(fpath)}")

        for _, v in df.iterrows():
            cx_w = float(v.X_um)
            cy_w = float(v.Y_um)
            r    = float(v.Radius_um)

            hbm_id, cx_d, cy_d = _wafer_to_die(cx_w, cy_w)
            if hbm_id is None:
                continue

            ch_x_min = max(0, int((cx_d - r) / ch_w))
            ch_x_max = min(ch_gx - 1, int((cx_d + r) / ch_w))
            ch_y_min = max(0, int((cy_d - r) / ch_h))
            ch_y_max = min(ch_gy - 1, int((cy_d + r) / ch_h))

            for cy_idx in range(ch_y_min, ch_y_max + 1):
                for cx_idx in range(ch_x_min, ch_x_max + 1):
                    ch_id = cy_idx * ch_gx + cx_idx

                    bk_x_min = max(0, int((cx_d - r - cx_idx * ch_w) / bk_w))
                    bk_x_max = min(bk_gx - 1,
                                   int((cx_d + r - cx_idx * ch_w) / bk_w))
                    bk_y_min = max(0, int((cy_d - r - cy_idx * ch_h) / bk_h))
                    bk_y_max = min(bk_gy - 1,
                                   int((cy_d + r - cy_idx * ch_h) / bk_h))

                    for by in range(bk_y_min, bk_y_max + 1):
                        for bx in range(bk_x_min, bk_x_max + 1):
                            bk_id = by * bk_gx + bx
                            rx0   = cx_idx * ch_w + bx * bk_w
                            ry0   = cy_idx * ch_h + by * bk_h

                            frac = circle_rect_overlap_fraction(
                                cx_d, cy_d, r, rx0, ry0, bk_w, bk_h)

                            if frac <= 0:
                                continue

                            key = (hbm_id, ch_id, layer_id, bk_id)
                            if key not in bank_status:
                                bank_status[key] = frac
                            else:
                                bank_status[key] = min(1.0, bank_status[key] + frac)

        print(f"[Group {group_idx}][Layer {layer_id}] done")

    rows = []
    for (hbm_id, ch_id, layer_id, bk_id), frac in bank_status.items():
        is_fail = 1 if frac >= threshold else 0
        rows.append((hbm_id, ch_id, layer_id, bk_id, round(frac, 4), is_fail))

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",            required=True)
    parser.add_argument("--input_dir",         required=True)
    parser.add_argument("--output",            default="output/bank_fail.csv")
    parser.add_argument("--stack",             type=int,   default=8)
    parser.add_argument("--ch_gx",             type=int,   default=4)
    parser.add_argument("--ch_gy",             type=int,   default=4)
    parser.add_argument("--bk_gx",             type=int,   default=2)
    parser.add_argument("--bk_gy",             type=int,   default=2)
    parser.add_argument("--spare_rows",        type=int,   default=4)
    parser.add_argument("--total_rows",        type=int,   default=16384)
    parser.add_argument("--overlap_threshold", type=float, default=None,
                        help="Override BANK_FAIL threshold (fraction). "
                             "Default: spare_rows / total_rows")
    args = parser.parse_args()

    cfg   = load_config(args.config)
    sim   = cfg["w2w_simulation"]
    die_w = float(sim["DIE_W_um"])
    die_h = float(sim["DIE_L_um"])
    waf_r = float(sim["WAF_R_um"])

    ch_w = die_w / args.ch_gx
    ch_h = die_h / args.ch_gy
    bk_w = ch_w  / args.bk_gx
    bk_h = ch_h  / args.bk_gy

    if args.overlap_threshold is not None:
        threshold = args.overlap_threshold
    else:
        threshold = args.spare_rows / args.total_rows

    print(f"[Config] BANK_FAIL threshold = {threshold:.6f} ({threshold*100:.4f}%)")

    die_origins  = build_die_origins(die_w, die_h, waf_r)
    n_valid_dies = len(die_origins)
    die_id_map   = {(ix, iy): i for i, (ix, iy, ox, oy) in enumerate(die_origins)}
    print(f"[Config] Valid complete dies on wafer: {n_valid_dies}")

    # --- Auto-detect all void map files and group by stack size ---
    all_files   = scan_void_files(args.input_dir)
    total_files = len(all_files)
    n_groups    = total_files // args.stack
    remainder   = total_files % args.stack

    print(f"[Scan] Found {total_files} void map files in {args.input_dir}")
    print(f"[Scan] Stack size = {args.stack} -> {n_groups} complete groups"
          + (f", {remainder} leftover file(s) skipped" if remainder > 0 else ""))

    if n_groups == 0:
        print("[ERROR] Not enough files to form even one complete group. Exiting.")
        return

    # --- Process all groups and accumulate results ---
    all_rows = []
    for group_idx in range(n_groups):
        group_files = all_files[group_idx * args.stack : (group_idx + 1) * args.stack]
        epoch_ids   = [e for e, _ in group_files]
        hbm_start   = group_idx * n_valid_dies
        hbm_end     = hbm_start + n_valid_dies - 1
        print(f"\n[Group {group_idx}] epochs={epoch_ids} | HBM ID {hbm_start} ~ {hbm_end}")

        rows = process_group(
            group_files, group_idx, n_valid_dies, die_origins, die_id_map,
            die_w, die_h, args.ch_gx, args.ch_gy, args.bk_gx, args.bk_gy,
            ch_w, ch_h, bk_w, bk_h, threshold
        )
        all_rows.extend(rows)

    # --- Build and write final combined DataFrame ---
    out = pd.DataFrame(all_rows, columns=[
        "HBMID", "ChannelID", "LayerID", "BankID",
        "VoidCoverFraction", "BankFail"
    ])
    out.sort_values(["HBMID", "LayerID", "ChannelID", "BankID"], inplace=True)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    out.to_csv(args.output, index=False)

    # --- Summary ---
    banks_per_die   = args.stack * args.ch_gx * args.ch_gy * args.bk_gx * args.bk_gy
    total_hbm_dies  = n_groups * n_valid_dies
    total_all_banks = total_hbm_dies * banks_per_die
    failed_banks    = int(out["BankFail"].sum())
    affected_banks  = len(out)
    repair_banks    = affected_banks - failed_banks
    faulty_die_ids  = set(out.loc[out["BankFail"] == 1, "HBMID"].unique())
    n_faulty_dies   = len(faulty_die_ids)
    n_perfect_dies  = total_hbm_dies - n_faulty_dies
    threshold_pct   = threshold * 100

    print("\n" + "="*58)
    print("           BANK FAULT ANALYSIS SUMMARY")
    print("="*58)
    print(f"  Wafer diameter              : {waf_r*2/1000:.0f} mm")
    print(f"  Die size                    : {die_w:.0f} x {die_h:.0f} um")
    print(f"  Valid complete dies / wafer : {n_valid_dies:>8}")
    print(f"  Total groups (HBM stacks)   : {n_groups:>8}")
    print(f"  Total HBM dies simulated    : {total_hbm_dies:>8}")
    print(f"  HBM ID range                : 0 ~ {total_hbm_dies - 1}")
    print(f"  Banks per die               : {banks_per_die:>8}")
    print(f"  Total banks in simulation   : {total_all_banks:>8}")
    print(f"  {'-'*50}")
    print(f"  Spare rows per bank         : {args.spare_rows}")
    print(f"  Total rows per bank         : {args.total_rows}")
    print(f"  BANK_FAIL threshold         : {args.spare_rows}/{args.total_rows} = {threshold_pct:.3f}%")
    print(f"  {'-'*50}")
    print(f"  Banks with any void overlap : {affected_banks:>8}")
    print(f"  BANK_FAIL (bonding void)    : {failed_banks:>8}  ({failed_banks/total_all_banks*100:.2f}%)")
    print(f"  Repairable (row remap)      : {repair_banks:>8}  ({repair_banks/total_all_banks*100:.2f}%)")
    print(f"  Healthy banks               : {total_all_banks - failed_banks:>8}  "
          f"({(total_all_banks - failed_banks)/total_all_banks*100:.2f}%)")
    print(f"  {'-'*50}")
    print(f"  Avg void cover / bank       : {out['VoidCoverFraction'].mean()*100:>7.1f}%")
    print(f"  {'-'*50}")
    print(f"  Total HBM dies              : {total_hbm_dies:>8}")
    print(f"  Faulty HBM dies             : {n_faulty_dies:>8}  ({n_faulty_dies/total_hbm_dies*100:.2f}%)")
    print(f"  Perfect HBM dies            : {n_perfect_dies:>8}  ({n_perfect_dies/total_hbm_dies*100:.2f}%)")
    print("="*58)
    print(f"  Output saved -> {args.output}")
    print("="*58 + "\n")


if __name__ == "__main__":
    main()
