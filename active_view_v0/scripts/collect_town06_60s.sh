#!/usr/bin/env bash
set -euo pipefail

# Start CARLA and activate the collection environment first.
# bash scripts/collect_town06_60s.sh          # Collect scenes 0001–0015, then eval on GPUs 0/1/6/7
# bash scripts/collect_town06_60s.sh 004      # Collect only scene 0004
# BATCH=20261125_220000 bash scripts/collect_town06_60s.sh  # Resume a batch
# SKIP_EVAL=1 bash scripts/collect_town06_60s.sh           # 只采集，不跑评测
# EVAL_GPUS="0 1 6 7" BS=5 bash scripts/collect_town06_60s.sh  # 自定义评测卡号 / batch size（默认即如此）
# 评测结束后自动生成批次级总报告 where2comm_report_all.txt（也可手动：
#   python scripts/merge_where2comm_reports.py <batch_dir>）

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash $0 [scene number 1–15 ...] (default: 1–15; grid only)"
  echo "采集完成后自动用 EVAL_GPUS（默认 0 1 6 7）并行跑 Where2comm 评测；SKIP_EVAL=1 跳过评测。"
  echo "评测结束后自动合并各 scene 报告为 where2comm_report_all.txt。"
  echo "Optional environment variables: PROJECT, ACTIVEVIEW_DATA_ROOT, DATA_ROOT, BATCH,"
  echo "  SKIP_EVAL, EVAL_GPUS, BS, EVAL_PY, OPENCOOD_ROOT"
  exit 0
fi

if (( $# == 0 )); then
  set -- {1..15}
fi
for selected in "$@"; do
  if [[ ! "$selected" =~ ^[0-9]{1,4}$ ]] || (( 10#$selected < 1 || 10#$selected > 15 )); then
    echo "无效场景编号：$selected（应为 0001–0015）" >&2
    exit 2
  fi
done

PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
DATA_ROOT="${DATA_ROOT:-${ACTIVEVIEW_DATA_ROOT:-/mnt/disk_4/suyi/datasets/active_view_v1}/Town06/grid_60s}"
BATCH="${BATCH:-$(date +%Y%m%d_%H%M%S)}"
if [[ ! "$BATCH" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "无效批次名：$BATCH" >&2
  exit 2
fi

mkdir -p "$DATA_ROOT"
BATCH_DIR="$(cd "$DATA_ROOT" && pwd -P)/$BATCH"
LOG_DIR="$BATCH_DIR/logs"
mkdir -p "$LOG_DIR" "$BATCH_DIR/configs"
cd "$PROJECT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

collection_complete() {
  python - "$1/collection_status.json" <<'PY'
import json
import sys
from pathlib import Path

try:
    status = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if isinstance(status, dict) and status.get("status") == "complete"
         and status.get("keyframe_count") == 600 else 1)
PY
}

failed=()
done_scenes=()   # 本轮采集完成的场景（含跳过时已完整的），采集后交给评测
eval_failed=()   # 评测失败的场景
eval_skipped=0
echo "采集批次：$BATCH_DIR"
for selected in "$@"; do
  printf -v scene 'scene_%04d' "$((10#$selected))"
  scene_dir="$BATCH_DIR/$scene"
  config="$BATCH_DIR/configs/$scene.yaml"
  log="$LOG_DIR/$scene.log"

  if [[ -e "$scene_dir" ]]; then
    if collection_complete "$scene_dir"; then
      echo "SKIP $scene：已有完整的 600 帧"
      done_scenes+=("$scene")
    else
      echo "SKIP $scene：已有不完整的输出；请用新的 BATCH 补采" >&2
      failed+=("$scene")
    fi
    continue
  fi

  echo "START $scene  日志：$log"
  if (
    python - "$scene" "$BATCH_DIR" "$config" <<'PY' &&
import math
import os
import sys

from active_view_v0.config import dump_effective_config
from active_view_v0.dataset_scene import resolve_scene

scene, root, config = sys.argv[1:]
spec = resolve_scene(f"Town06/{scene}")
cfg = spec.config
if (spec.frame_count != 600 or not math.isclose(spec.dt, 0.1)
        or not math.isclose(cfg["regional"]["collection_interval_s"], 0.1)
        or cfg["grid"]["size"] != 5):
    raise SystemExit(f"{spec.scene_id}: 需要 600 帧、10 Hz、5×5 UAV 网格")

for name, key, cast in (
    ("ACTIVEVIEW_CARLA_HOST", "host", str),
    ("ACTIVEVIEW_CARLA_PORT", "port", int),
    ("ACTIVEVIEW_TM_PORT", "traffic_manager_port", int),
):
    if name in os.environ:
        cfg["carla"][key] = cast(os.environ[name])
cfg["output"] = {"root": root, "run_name": scene}
dump_effective_config(cfg, config)
PY
    python -u -m active_view_v0.regional_collector --config "$config"
  ) 2>&1 | tee -a "$log" && collection_complete "$scene_dir"; then
    echo "DONE $scene  数据：$scene_dir"
    done_scenes+=("$scene")
  else
    echo "FAILED $scene  查看：$log" >&2
    failed+=("$scene")
  fi
done

# ---------------- Where2comm 并行评测（采集完成后，默认用卡 0/1/6/7） ----------------
# 只评测本轮采集成功的场景；单个 scene 采集失败不影响其余场景进评测队列。
if [[ ${SKIP_EVAL:-0} == 1 ]]; then
  echo "SKIP_EVAL=1，跳过 Where2comm 评测"
elif (( ${#done_scenes[@]} == 0 )); then
  echo "没有采集完成的场景，跳过评测"
else
  EVAL_PY="${EVAL_PY:-$(dirname "$PROJECT")/conda_envs/activeair-det/bin/python}"
  MODEL_DIR="$PROJECT/checkpoints/airv2x_intermediate_where2comm/release"
  CHECKPOINT="$MODEL_DIR/net_epoch16.pth"
  OPENCOOD_ROOT="${OPENCOOD_ROOT:-/mnt/disk_4/suyi/active_airv2x/code/Airv2x_gs}"
  BS="${BS:-5}"
  EVAL_GPUS="${EVAL_GPUS:-0 1 6 7}"
  EVAL_LOG_DIR="$BATCH_DIR/where2comm_logs"
  mkdir -p "$EVAL_LOG_DIR"

  missing_dep=()
  for dep in "$EVAL_PY" "$MODEL_DIR/config.yaml" "$CHECKPOINT" "$OPENCOOD_ROOT"; do
    [[ -e "$dep" ]] || missing_dep+=("$dep")
  done
  if (( ${#missing_dep[@]} > 0 )); then
    echo "评测依赖缺失，跳过评测：${missing_dep[*]}" >&2
    eval_skipped=1
  else
    # 残留的 CUDA_VISIBLE_DEVICES 会让 --device cuda:N 错位或报 invalid device ordinal
    # （同 eval_town04_60s_par.sh：scene_0008 等曾因此瞬间失败）。
    unset CUDA_VISIBLE_DEVICES
    if ! device_count=$("$EVAL_PY" -c "import torch; print(torch.cuda.device_count())"); then
      echo "无法读取 torch CUDA 设备数，跳过评测（评测环境是否正确？）" >&2
      eval_skipped=1
    else
      echo "可见 GPU 数：$device_count；评测队列卡号：$EVAL_GPUS"
      gpu_ok=1
      for g in $EVAL_GPUS; do
        if (( 10#$g >= device_count )); then
          echo "GPU $g 不可见（只有 $device_count 张）" >&2
          gpu_ok=0
        fi
      done
      if (( ! gpu_ok )); then
        echo "评测卡号不可用，退出。" >&2
        exit 2
      fi

      if pgrep -f "CarlaUE4" >/dev/null 2>&1; then
        echo "提示：CARLA 仍在运行，会占用显存；若评测 OOM 请先停掉 CARLA 后用 BATCH=… 重跑评测。" >&2
      fi

      eval_scene() {
        local scene="$1" dev="$2"
        local dir="$BATCH_DIR/$scene"
        local report="$dir/where2comm_eval/where2comm_report.txt"
        if [[ -f "$report" ]]; then
          echo "SKIP-EVAL $scene：已有报告"
          return 0
        fi
        echo "[$dev] EVAL $scene  日志：$EVAL_LOG_DIR/$scene.log"
        if "$EVAL_PY" -u -m active_view_v0.where2comm_eval "$dir" \
            --model-dir "$MODEL_DIR" --checkpoint "$CHECKPOINT" \
            --opencood-root "$OPENCOOD_ROOT" \
            --device "$dev" --batch-size "$BS" --overwrite \
            2>&1 | tee "$EVAL_LOG_DIR/$scene.log"; then
          echo "DONE-EVAL $scene  报告：$report"
        else
          echo "FAILED-EVAL $scene  查看：$EVAL_LOG_DIR/$scene.log" >&2
          return 1
        fi
      }

      eval_queue() {
        local dev="$1"; shift
        for scene in "$@"; do
          eval_scene "$scene" "$dev" || echo "PAR-FAILED $dev: $scene" >&2
        done
      }

      # 轮询分配（当前默认 15 个场景 → 4/4/4/3）：
      #   cuda:0 → scene_0001 scene_0005 scene_0009 scene_0013
      #   cuda:1 → scene_0002 scene_0006 scene_0010 scene_0014
      #   cuda:6 → scene_0003 scene_0007 scene_0011 scene_0015
      #   cuda:7 → scene_0004 scene_0008 scene_0012
      gpu_list=($EVAL_GPUS)
      queue_scenes=()
      for idx in "${!gpu_list[@]}"; do queue_scenes[$idx]=""; done
      i=0
      for scene in "${done_scenes[@]}"; do
        qi=$(( i % ${#gpu_list[@]} ))
        queue_scenes[$qi]+=" $scene"
        i=$(( i + 1 ))
      done
      for idx in "${!gpu_list[@]}"; do
        [[ -n ${queue_scenes[$idx]} ]] || continue
        eval_queue "cuda:${gpu_list[$idx]}" ${queue_scenes[$idx]} &
      done
      wait

      # 后台队列的失败用最终产物兜底核查：没有报告即视为失败
      for scene in "${done_scenes[@]}"; do
        if [[ ! -f "$BATCH_DIR/$scene/where2comm_eval/where2comm_report.txt" ]]; then
          eval_failed+=("$scene")
        fi
      done

      # 数据集评测完成后，把本批次所有 scene 的报告拼成一份总报告
      if "$EVAL_PY" scripts/merge_where2comm_reports.py "$BATCH_DIR"; then
        echo "合并总报告：$BATCH_DIR/where2comm_report_all.txt"
      else
        echo "合并总报告失败（不影响采集/评测产物；可手动重跑：$EVAL_PY scripts/merge_where2comm_reports.py $BATCH_DIR）" >&2
      fi
    fi
  fi
fi

# ---------------- 汇总 ----------------
if (( ${#failed[@]} > 0 )); then
  echo "未完成采集：${failed[*]}。日志：$LOG_DIR" >&2
fi
if (( ${#eval_failed[@]} > 0 )); then
  echo "评测失败：${eval_failed[*]}。日志：$EVAL_LOG_DIR" >&2
fi
if (( ${#failed[@]} > 0 || ${#eval_failed[@]} > 0 )); then
  exit 1
fi
if (( eval_skipped == 1 )); then
  echo "所选场景采集完成（评测被跳过）。批次：$BATCH_DIR"
else
  echo "所选场景采集+评测完成。批次：$BATCH_DIR"
  echo "逐场景报告：$BATCH_DIR/scene_*/where2comm_eval/where2comm_report.txt"
  echo "总报告：$BATCH_DIR/where2comm_report_all.txt"
fi
