#!/usr/bin/env python3
"""Compare a batch-size test eval output against a cached reference output.

Usage:
    python where2comm_bs_check.py <NEW_EVAL_DIR> <REF_EVAL_DIR>

Every predictions/<variant>/<frame>.npz found in NEW is matched against the
same relative path in REF.  gt_* arrays must match exactly; boxes/scores/
labels are compared with a tolerance (batched matmul reorders float ops, so
tiny differences are expected — anything <= 1e-2 on box coordinates is fine
for AP purposes).
"""
import sys
from pathlib import Path

import numpy as np

TOL = 1e-2


def main() -> int:
    new_dir, ref_dir = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(new_dir.glob("predictions/*/*.npz"))
    if not files:
        print(f"no predictions under {new_dir}")
        return 1
    worst = 0.0
    mismatches = 0
    missing = 0
    checked = 0
    for path in files:
        ref_path = ref_dir / path.relative_to(new_dir)
        if not ref_path.is_file():
            missing += 1
            print(f"MISSING reference for {path.relative_to(new_dir)}")
            continue
        with np.load(path, allow_pickle=False) as new, np.load(
            ref_path, allow_pickle=False
        ) as ref:
            checked += 1
            for key in ("gt_boxes", "gt_hwl", "gt_actor_ids"):
                if not np.array_equal(new[key], ref[key]):
                    print(f"GT MISMATCH at {path.relative_to(new_dir)} ({key})")
                    mismatches += 1
            if len(new["boxes"]) != len(ref["boxes"]):
                mismatches += 1
                print(
                    f"COUNT MISMATCH at {path.relative_to(new_dir)}: "
                    f"{len(new['boxes'])} vs {len(ref['boxes'])}"
                )
                continue
            if len(new["boxes"]) == 0:
                continue
            for key in ("boxes", "scores", "labels"):
                diff = float(np.max(np.abs(new[key] - ref[key])))
                worst = max(worst, diff)
    print(
        f"checked {checked} files, missing refs {missing}, "
        f"mismatched {mismatches}, max abs diff {worst:.2e} "
        f"({'PASS' if mismatches == 0 and worst <= TOL else 'FAIL'})"
    )
    return 0 if mismatches == 0 and worst <= TOL else 1


if __name__ == "__main__":
    raise SystemExit(main())
