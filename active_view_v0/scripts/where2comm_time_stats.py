#!/usr/bin/env python3
"""GT-stability statistics for where2comm eval runs.

Two kinds of streaks over consecutive frames, both with the SAME GT filtering
as the evaluation (accepted_classes / ignore_roles / lidar_range, reused from
where2comm_eval.gt_boxes_in_ego):

  count-streaks  GT COUNT is constant        (what the raw number shows)
  id-streaks     GT ACTOR-ID SET is constant (the scene truly kept the same
                 vehicles; count alone misses an exchange of equal count)

Each count-streak also reports ids_changed = number of ID-set switches inside
it, so a long count-streak with ids_changed > 0 is a "fake static" period:
the number never moved but vehicles were swapped.

Per streak, ego and GT-actor world displacements (start -> end) are reported:
  ego_m (m), ego_moved 0/1, car_mean_m / car_max_m (actors present at both ends)
Labels (MOTION_THRESH = 0.1 m over the streak):
  frozen    ego still, cars still          -> scene truly static
  co_moving ego moved, cars moved in world -> ego driving with the traffic
  cars_only ego still, cars moving         -> traffic passing a stationary ego
  ego_only  only ego moving                -> ego leaving the group behind

Writes where2comm_gt_stability.txt into the run root and prints it.

Usage:
    python where2comm_time_stats.py [RUN_ROOT]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/disk_4/suyi/V2x_dataset_runtime/active_view_v0/src")
from active_view_v0.config import load_config
from active_view_v0.where2comm_eval import gt_boxes_in_ego

ROOT = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else "/mnt/disk_4/suyi/datasets/active_view_v1/Town03/grid_60s/20261124_185651"
)
MOTION_THRESH = 0.1  # meters, over the whole streak
MIN_STREAK_S = 1.0   # streaks shorter than this are omitted from the tables


def split_streaks(frames, key):
    streaks = []
    start = 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or key(frames[i]) != key(frames[start]):
            streaks.append(frames[start:i])
            start = i
    return streaks


def streak_row(streak):
    t0, t1 = streak[0][0], streak[-1][0]
    ego_disp = float(np.linalg.norm(streak[-1][3] - streak[0][3]))
    common = streak[0][4].keys() & streak[-1][4].keys()
    disps = [
        float(np.linalg.norm(streak[-1][4][a] - streak[0][4][a])) for a in common
    ]
    car_mean = float(np.mean(disps)) if disps else 0.0
    car_max = float(np.max(disps)) if disps else 0.0
    ego_moved = 1 if ego_disp >= MOTION_THRESH else 0
    cars_moved = car_mean >= MOTION_THRESH
    label = (
        "co_moving" if ego_moved and cars_moved
        else "ego_only" if ego_moved
        else "cars_only" if cars_moved
        else "frozen"
    )
    return t0, t1, ego_disp, ego_moved, car_mean, car_max, label


def main():
    out_parts = []
    summary_lines = []
    label_time = {"frozen": 0.0, "co_moving": 0.0, "cars_only": 0.0, "ego_only": 0.0}
    total_time = 0.0
    global_swap_time = 0.0

    for sdir in sorted(ROOT.glob("scene_*")):
        index_path = sdir / "where2comm_eval" / "prediction_index.json"
        if not (sdir / "manifest.jsonl").is_file() or not index_path.is_file():
            continue
        sid = sdir.name
        cfg = load_config(sdir / "effective_config.yaml")
        ignore_roles = list(cfg["scoring"].get("ignore_roles", []))
        index = json.loads(index_path.read_text(encoding="utf-8"))
        accepted_classes = list(index["accepted_classes"])
        lidar_range = list(index["lidar_range"])
        gt_by_frame = {
            r["keyframe_index"]: r["gt_count"]
            for r in index["records"]
            if r["variant"] == "__base_only__"
        }

        frames = []  # (elapsed, gt_count, frozenset(ids), ego_pos, {id: world_pos})
        for item in (
            json.loads(line)
            for line in (sdir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ):
            k = item["keyframe_index"]
            if k not in gt_by_frame:
                continue
            frame_json = json.loads(
                (sdir / item["path"] / "frame.json").read_text(encoding="utf-8")
            )
            ego_matrix = np.asarray(
                frame_json["sensors"]["ego_lidar"]["transform"]["matrix"],
                dtype=np.float64,
            )
            _, actor_ids, _ = gt_boxes_in_ego(
                frame_json,
                ego_matrix,
                ignored_roles=ignore_roles,
                accepted_classes=accepted_classes,
                lidar_range=lidar_range,
            )
            world = {}
            for actor in frame_json.get("gt", []):
                aid = int(actor.get("actor_id", -1))
                if aid in actor_ids:
                    m = np.asarray(
                        actor["actor_transform"]["matrix"], dtype=np.float64
                    )
                    world[aid] = m[:3, 3]
            frames.append(
                (
                    float(item["elapsed_s"]),
                    int(gt_by_frame[k]),
                    frozenset(actor_ids),
                    ego_matrix[:3, 3],
                    world,
                )
            )

        count_streaks = split_streaks(frames, lambda f: f[1])
        id_streaks = split_streaks(frames, lambda f: f[2])

        out_parts.append(f"{'=' * 88}")
        out_parts.append(
            f"{sid}: {len(frames)} frames | count-streaks={len(count_streaks)} | "
            f"id-streaks={len(id_streaks)}"
        )

        for title, streaks in (
            ("[A] GT COUNT constant", count_streaks),
            ("[B] GT ACTOR-ID SET constant", id_streaks),
        ):
            out_parts.append(f"-- {title} ({len(streaks)} streaks, >= {MIN_STREAK_S:.0f}s shown)")
            out_parts.append(
                f"{'start_s':>8} {'end_s':>8} {'dur_s':>6} {'nfrm':>5} {'GT':>3} "
                f"{'ids_chg':>7} {'ego_m':>7} {'move':>4} {'car_mean_m':>10} "
                f"{'car_max_m':>9}  label"
            )
            for streak in streaks:
                t0, t1, ego_disp, ego_moved, car_mean, car_max, label = streak_row(streak)
                if t1 - t0 < MIN_STREAK_S:
                    continue
                ids_chg = len({f[2] for f in streak}) - 1
                out_parts.append(
                    f"{t0:8.1f} {t1:8.1f} {t1 - t0:6.1f} {len(streak):5d} "
                    f"{streak[0][1]:3d} {ids_chg:7d} {ego_disp:7.2f} {ego_moved:4d} "
                    f"{car_mean:10.2f} {car_max:9.2f}  {label}"
                )

        # scene-level summary over count-streaks
        scene_label_time = {}
        scene_time = 0.0
        swap_time = 0.0
        for streak in count_streaks:
            t0, t1, _, _, _, _, label = streak_row(streak)
            dur = t1 - t0
            scene_time += dur
            scene_label_time[label] = scene_label_time.get(label, 0.0) + dur
            label_time[label] += dur
            total_time += dur
            if len({f[2] for f in streak}) > 1:
                swap_time += dur
                global_swap_time += dur
        longest_c = max(count_streaks, key=len)
        longest_i = max(id_streaks, key=len)
        shares = ", ".join(
            f"{lab}={100.0 * t / max(scene_time, 1e-9):.1f}%"
            for lab, t in sorted(scene_label_time.items(), key=lambda kv: -kv[1])
        )
        out_parts.append(
            f"summary: count-streaks longest {len(longest_c)}frm "
            f"({longest_c[-1][0] - longest_c[0][0]:.1f}s, GT={longest_c[0][1]}, "
            f"t={longest_c[0][0]:.1f}-{longest_c[-1][0]:.1f}s); id-streaks longest "
            f"{len(longest_i)}frm ({longest_i[-1][0] - longest_i[0][0]:.1f}s); "
            f"count-constant-but-ids-swapped {swap_time:.1f}s "
            f"({100.0 * swap_time / max(scene_time, 1e-9):.1f}%); {shares}"
        )
        summary_lines.append(
            f"{sid}: cntStrk={len(count_streaks)}(long {len(longest_c)}frm) "
            f"idStrk={len(id_streaks)}(long {len(longest_i)}frm) "
            f"swap={100.0 * swap_time / max(scene_time, 1e-9):.1f}% "
            + ", ".join(f"{lab}={100.0 * t / max(scene_time, 1e-9):.1f}%" for lab, t in sorted(scene_label_time.items(), key=lambda kv: -kv[1]))
        )

    out_parts.append("=" * 88)
    out_parts.append(
        f"AGGREGATE: total {total_time / 60.0:.1f} min; "
        f"count-constant-but-ids-swapped {global_swap_time / 60.0:.1f} min "
        f"({100.0 * global_swap_time / max(total_time, 1e-9):.1f}%); "
        + ", ".join(
            f"{lab}={100.0 * t / max(total_time, 1e-9):.1f}%"
            for lab, t in sorted(label_time.items(), key=lambda kv: -kv[1])
        )
    )
    out_parts.append("PER-SCENE:")
    out_parts.extend(f"  {line}" for line in summary_lines)

    report = "\n".join(out_parts) + "\n"
    out_path = ROOT / "where2comm_gt_stability.txt"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
