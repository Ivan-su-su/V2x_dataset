#!/usr/bin/env bash
set -euo pipefail

# Start CARLA and activate the collection environment (activeair-sim) first.
# Each scene is evaluated with Where2comm automatically once its 600 frames
# are complete; the eval runs on the activeair-det python, CARLA can stay up.
# bash scripts/collect_town04_60s.sh          # Collect scenes 0001–0015 + eval
# bash scripts/collect_town04_60s.sh 004      # Collect + eval only scene 0004
# BATCH=20261125_220000 bash scripts/collect_town04_60s.sh  # Resume a batch
# RUN_EVAL=0 bash scripts/collect_town04_60s.sh             # Collection only

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash $0 [scene number 1–15 ...]"
  echo "Optional environment variables: PROJECT, ACTIVEVIEW_DATA_ROOT, DATA_ROOT, BATCH"
  echo "Where2comm eval (auto after each scene): RUN_EVAL(0 禁用), EVAL_PYTHON, EVAL_DEVICE, BS, OPENCOOD_ROOT, CUDA_VISIBLE_DEVICES"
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
DATA_ROOT="${DATA_ROOT:-${ACTIVEVIEW_DATA_ROOT:-/mnt/disk_4/suyi/datasets/active_view_v1}/Town04/grid_60s}"
BATCH="${BATCH:-$(date +%Y%m%d_%H%M%S)}"
if [[ ! "$BATCH" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "无效批次名：$BATCH" >&2
  exit 2
fi

mkdir -p "$DATA_ROOT"
BATCH_DIR="$(cd "$DATA_ROOT" && pwd -P)/$BATCH"
LOG_DIR="$BATCH_DIR/logs"
EVAL_LOG_DIR="$BATCH_DIR/where2comm_logs"
mkdir -p "$LOG_DIR" "$BATCH_DIR/configs"
cd "$PROJECT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# ---- Where2comm 评测（与 Town03 eval 同款接口：active_view_v0.where2comm_eval）----
RUN_EVAL="${RUN_EVAL:-1}"
MODEL_DIR="$PROJECT/checkpoints/airv2x_intermediate_where2comm/release"
CHECKPOINT="$MODEL_DIR/net_epoch16.pth"
OPENCOOD_ROOT="${OPENCOOD_ROOT:-/mnt/disk_4/suyi/active_airv2x/code/Airv2x_gs}"
EVAL_PYTHON="${EVAL_PYTHON:-$(dirname "$PROJECT")/conda_envs/activeair-det/bin/python}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda:0}"
BS="${BS:-5}"  # UAV variants forwarded per pass; lower it if GPU memory is tight

eval_args=(--model-dir "$MODEL_DIR" --checkpoint "$CHECKPOINT" --device "$EVAL_DEVICE" --batch-size "$BS")
if [[ -d "$OPENCOOD_ROOT/opencood" ]]; then
  eval_args+=(--opencood-root "$OPENCOOD_ROOT")
fi

eval_scene() {
  local scene="$1" scene_dir="$2"
  local report="$scene_dir/where2comm_eval/where2comm_report.txt"
  local eval_log="$EVAL_LOG_DIR/$scene.log"

  if [[ -e "$report" ]]; then
    echo "SKIP-EVAL $scene：已有评测报告 $report"
    return 0
  fi
  echo "EVAL $scene  日志：$eval_log"
  if "$EVAL_PYTHON" -u -m active_view_v0.where2comm_eval "$scene_dir" \
      "${eval_args[@]}" 2>&1 | tee "$eval_log"; then
    echo "DONE-EVAL $scene  报告：$report"
  else
    echo "FAILED-EVAL $scene  查看：$eval_log" >&2
    return 1
  fi
}

if (( RUN_EVAL == 1 )); then
  mkdir -p "$EVAL_LOG_DIR"
  if [[ ! -x "$EVAL_PYTHON" ]]; then
    echo "评测 Python 不存在：$EVAL_PYTHON" >&2
    echo "可用 EVAL_PYTHON 指定 activeair-det 环境的 python，或 RUN_EVAL=0 跳过评测" >&2
    exit 2
  fi
  if ! "$EVAL_PYTHON" -c "import torch" >/dev/null 2>&1; then
    echo "评测 Python 无法 import torch：$EVAL_PYTHON" >&2
    exit 2
  fi
  if [[ ! -f "$MODEL_DIR/config.yaml" || ! -f "$CHECKPOINT" ]]; then
    echo "模型配置或权重不存在：$MODEL_DIR" >&2
    exit 2
  fi
  if [[ ! -d "$OPENCOOD_ROOT/opencood" ]]; then
    echo "OPENCOOD_ROOT 下没有 opencood 包：$OPENCOOD_ROOT" >&2
    exit 2
  fi
fi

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
eval_failed=()
echo "采集批次：$BATCH_DIR"
for selected in "$@"; do
  printf -v scene 'scene_%04d' "$((10#$selected))"
  scene_dir="$BATCH_DIR/$scene"
  config="$BATCH_DIR/configs/$scene.yaml"
  log="$LOG_DIR/$scene.log"
  collected=0

  if [[ -e "$scene_dir" ]]; then
    if collection_complete "$scene_dir"; then
      echo "SKIP $scene：已有完整的 600 帧"
      collected=1
    else
      echo "SKIP $scene：已有不完整的输出；请用新的 BATCH 补采" >&2
      failed+=("$scene")
    fi
  else
    echo "START $scene  日志：$log"
    if (
      python - "$scene" "$BATCH_DIR" "$config" <<'PY' &&
import math
import os
import sys

from active_view_v0.config import dump_effective_config
from active_view_v0.dataset_scene import resolve_scene

scene, root, config = sys.argv[1:]
spec = resolve_scene(f"Town04/{scene}")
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
      collected=1
    else
      echo "FAILED $scene  查看：$log" >&2
      failed+=("$scene")
    fi
  fi

  if (( collected == 1 && RUN_EVAL == 1 )); then
    eval_scene "$scene" "$scene_dir" || eval_failed+=("$scene")
  fi
done

if (( ${#failed[@]} > 0 )); then
  echo "未完成采集：${failed[*]}。日志：$LOG_DIR" >&2
  exit 1
fi
if (( ${#eval_failed[@]} > 0 )); then
  echo "采集完成，但评测失败：${eval_failed[*]}。重跑同一命令可只补评测。日志：$EVAL_LOG_DIR" >&2
  exit 1
fi
if (( RUN_EVAL == 1 )); then
  echo "所选场景采集并完成 Where2comm 评测。批次：$BATCH_DIR"
else
  echo "所选场景采集完成（RUN_EVAL=0，未评测）。批次：$BATCH_DIR"
fi
