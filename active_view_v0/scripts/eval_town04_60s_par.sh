#!/usr/bin/env bash
set -euo pipefail

# Town04 grid_60s 批量评测并行版：等正在跑的 scene_0007 结束后，
# 用 4 张卡（卡7 + 0/1/2）并行补完剩余场景，每张卡串行跑 2 个 scene。
#
#   bash scripts/eval_town04_60s_par.sh
#
# 行为说明：
# 1. 轮询等待 scene_0007 的评测报告生成（正在跑的那一轮）；
# 2. 随后停掉仍在运行的顺序脚本 collect_town04_60s.sh，防止它接着
#    在卡7上抢跑 scene_0008（若其已抢跑则一并终止，稍后由本脚本重跑）；
# 3. 按下面的队列并行评测：卡内两个场景串行，卡间并行。
#    已有报告的场景自动 SKIP；无报告但有半成品输出的用 --overwrite 重算。

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
BATCH="${BATCH:-/mnt/disk_4/suyi/datasets/active_view_v1/Town04/grid_60s/20261125_230523}"
EVAL_PY="${EVAL_PY:-$(dirname "$PROJECT")/conda_envs/activeair-det/bin/python}"
MODEL_DIR="$PROJECT/checkpoints/airv2x_intermediate_where2comm/release"
CHECKPOINT="$MODEL_DIR/net_epoch16.pth"
OPENCOOD_ROOT="${OPENCOOD_ROOT:-/mnt/disk_4/suyi/active_airv2x/code/Airv2x_gs}"
BS="${BS:-5}"
LOG_DIR="$BATCH/where2comm_logs"
mkdir -p "$LOG_DIR"
export PYTHONPATH="$PROJECT/src${PYTHONPATH:+:$PYTHONPATH}"

# 关键：shell 里残留的 CUDA_VISIBLE_DEVICES 会让 --device cuda:N 错位或
# 报 invalid device ordinal（scene_0008 等六个场景曾因此瞬间失败）。
unset CUDA_VISIBLE_DEVICES

# 单实例保护：避免两个实例并发写同一场景的输出
exec 9>"$LOG_DIR/.par_eval.lock"
if ! flock -n 9; then
  echo "已有 eval_town04_60s_par.sh 实例在运行，退出。" >&2
  exit 3
fi

for f in "$EVAL_PY" "$MODEL_DIR/config.yaml" "$CHECKPOINT"; do
  [[ -e "$f" ]] || { echo "缺少 $f" >&2; exit 2; }
done

device_count=$("$EVAL_PY" -c "import torch; print(torch.cuda.device_count())")
echo "可见 GPU 数：$device_count"
(( device_count >= 3 )) || { echo "可见 GPU 少于 3 张，无法按 4 卡队列运行" >&2; exit 2; }

echo "等待 scene_0007 评测结束..."
until [[ -f "$BATCH/scene_0007/where2comm_eval/where2comm_report.txt" ]] \
    && ! pgrep -f "where2comm_eval.*scene_0007" >/dev/null; do
  sleep 20
done
echo "$(date '+%F %T') scene_0007 已完成"

if pkill -f collect_town04_60s.sh 2>/dev/null; then
  echo "已停止顺序脚本 collect_town04_60s.sh"
else
  echo "顺序脚本已不在运行"
fi
# 顺序脚本可能已抢先启动 scene_0008 的评测：终止残留进程，稍后由本脚本用 --overwrite 重跑
pkill -f "where2comm_eval.*scene_0008" 2>/dev/null || true
sleep 5

run_scene() {
  local scene="$1" dev="$2"
  local dir="$BATCH/$scene"
  local report="$dir/where2comm_eval/where2comm_report.txt"
  if [[ -f "$report" ]]; then
    echo "SKIP $scene：已有报告"
    return 0
  fi
  echo "[$dev] EVAL $scene  日志：$LOG_DIR/$scene.log"
  if "$EVAL_PY" -u -m active_view_v0.where2comm_eval "$dir" \
      --model-dir "$MODEL_DIR" --checkpoint "$CHECKPOINT" \
      --opencood-root "$OPENCOOD_ROOT" \
      --device "$dev" --batch-size "$BS" --overwrite \
      2>&1 | tee "$LOG_DIR/$scene.log"; then
    echo "DONE-EVAL $scene  报告：$report"
  else
    echo "FAILED-EVAL $scene  查看：$LOG_DIR/$scene.log" >&2
    return 1
  fi
}

queue() {
  local dev="$1"; shift
  local failed=()
  for scene in "$@"; do
    run_scene "$scene" "$dev" || failed+=("$scene")
  done
  (( ${#failed[@]} == 0 )) || echo "PAR-FAILED $dev: ${failed[*]}" >&2
}

# 卡7：0008、0009；卡0：0010、0011；卡1：0012、0013；卡2：0014、0015
queue cuda:7 scene_0008 scene_0009 &
queue cuda:0 scene_0010 scene_0011 &
queue cuda:1 scene_0012 scene_0013 &
queue cuda:2 scene_0014 scene_0015 &
wait

echo "$(date '+%F %T') 全部队列结束。逐场景报告：$BATCH/scene_*/where2comm_eval/where2comm_report.txt"
