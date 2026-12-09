#!/usr/bin/env python3
"""把一个批次下各 scene 的 where2comm_report.txt 合并成一份总报告。

用法:
  python scripts/merge_where2comm_reports.py <batch_dir> [--output PATH]

默认输出 <batch_dir>/where2comm_report_all.txt。
扫描 <batch_dir>/scene_*/where2comm_eval/where2comm_report.txt；
有 scene 目录但缺报告时会在总报告头部列出 Missing reports。
汇总表取 speed_constrained_detector_oracle 的 AP50/R50，与各场景报告原文一致。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

REPORT_REL = Path("where2comm_eval") / "where2comm_report.txt"
SUMMARY_ROW = "speed_constrained_detector_oracle"
TITLE_LINE_PREFIX = "Active AirV2X"
RULE_LINE = "=" * 80
SECTION_RULE = "-" * 80
FOOTER_PREFIXES = (
    "The detector-oracle uses GT only",
    "If transfer sanity fails",
)
FIELD_KEYS = ("Verdict", "Reason", "Transfer sanity", "Frames / candidates", "Best fixed UAV")
METRIC_LINE_RE = re.compile(
    r"^\s+(?P<name>\S+)\s+AP30=\s*(?P<ap30>-?[\d.]+)\s+AP50=\s*(?P<ap50>-?[\d.]+)\s+"
    r"R50=\s*(?P<r50>-?[\d.]+)\s+move=\s*(?P<move>-?[\d.]+)m\s*$"
)


def parse_report(path: Path):
    """返回 (fields, metrics, body_lines)。body 为 Verdict..最后一个指标行的原文。"""
    fields: dict[str, str] = {}
    metrics: dict[str, re.Match] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    last_metric_idx = None
    for idx, line in enumerate(lines):
        for key in FIELD_KEYS:
            if line.startswith(key + ":"):
                fields[key] = line[len(key) + 1:].strip()
        m = METRIC_LINE_RE.match(line)
        if m:
            metrics[m.group("name")] = m
            last_metric_idx = idx
    if "Verdict" not in fields or last_metric_idx is None:
        raise ValueError("缺少 Verdict 或指标行")

    body = lines[: last_metric_idx + 1]
    # 去掉每个文件重复的标题两行（总报告头部已有一份）
    while body and (body[0].startswith(TITLE_LINE_PREFIX) or set(body[0]) <= {"="}):
        body.pop(0)
    if not body:
        raise ValueError("正文为空")

    notes: list[str] = []
    for line in lines[last_metric_idx + 1:]:
        if not line.strip():
            continue
        if any(line.startswith(p) for p in FOOTER_PREFIXES):
            if line not in notes:
                notes.append(line)
        else:
            print(f"警告：{path} 尾部有未识别内容，已忽略：{line!r}", file=sys.stderr)
    return fields, metrics, body, notes


def main() -> int:
    ap = argparse.ArgumentParser(description="合并批次内各 scene 的 where2comm 报告")
    ap.add_argument("batch_dir", type=Path)
    ap.add_argument("--output", type=Path, default=None,
                    help="输出路径（默认 <batch_dir>/where2comm_report_all.txt）")
    args = ap.parse_args()
    batch_dir = args.batch_dir
    output = args.output or batch_dir / "where2comm_report_all.txt"

    scene_dirs = sorted(p for p in batch_dir.glob("scene_*") if p.is_dir())
    reports: list[tuple[str, Path]] = []
    missing: list[str] = []
    for d in scene_dirs:
        r = d / REPORT_REL
        if r.is_file():
            reports.append((d.name, r))
        else:
            missing.append(d.name)
    if not reports:
        print(f"错误：{batch_dir} 下没有找到任何 {REPORT_REL}", file=sys.stderr)
        return 1

    parsed = []
    for scene, path in reports:
        try:
            fields, metrics, body, notes = parse_report(path)
        except (OSError, ValueError) as exc:
            print(f"警告：跳过 {path}：{exc}", file=sys.stderr)
            continue
        parsed.append((scene, fields, metrics, body, notes))
    if not parsed:
        print("错误：所有报告都无法解析", file=sys.stderr)
        return 1

    verdict_counts = Counter(fields["Verdict"] for _, fields, *_ in parsed)
    verdict_summary = ", ".join(f"{n} {v}" for v, n in
                                sorted(verdict_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    sanity = {fields.get("Transfer sanity", "?") for _, fields, *_ in parsed}
    frames = {fields.get("Frames / candidates", "?") for _, fields, *_ in parsed}

    out: list[str] = []
    out.append(RULE_LINE)
    out.append("Active AirV2X — Where2comm checkpoint evaluation (MERGED, all scenes)")
    out.append(RULE_LINE)
    out.append(f"Source:         {batch_dir.resolve()}")
    out.append(f"Scenes merged:  {len(parsed)} ({parsed[0][0]} .. {parsed[-1][0]})")
    out.append(f"Merged on:      {date.today().isoformat()}")
    out.append(f"Verdicts:       {verdict_summary}")
    if sanity == {"PASS"}:
        out.append(f"Transfer sanity: PASS in all {len(parsed)} scenes")
    else:
        out.append(f"Transfer sanity: NOT uniform ({', '.join(sorted(sanity))})")
    if len(frames) == 1:
        out.append(f"Frames / candidates per scene: {frames.pop()}")
    if missing:
        out.append(f"Missing reports: {', '.join(missing)}")

    out.append("")
    out.append("Summary across scenes (class-agnostic BEV, speed_constrained_detector_oracle):")
    out.append(f"  {'scene':<12}{'verdict':<30}{'best fixed':<13}{'AP50':>5}   {'R50':>6}")
    for scene, fields, metrics, *_ in parsed:
        row = metrics.get(SUMMARY_ROW)
        ap50 = row.group("ap50") if row else "-"
        r50 = row.group("r50") if row else "-"
        out.append(f"  {scene:<12}{fields.get('Verdict', '-'):<30}"
                   f"{fields.get('Best fixed UAV', '-'):<13}{ap50:>5}   {r50:>6}")

    out.append("")
    out.append(RULE_LINE)
    out.append("Per-scene reports")
    out.append(RULE_LINE)
    all_notes: list[str] = []
    for scene, _fields, _metrics, body, notes in parsed:
        out.append("")
        out.append(SECTION_RULE)
        out.append(f"[{scene}]")
        out.append(SECTION_RULE)
        out.extend(body)
        out.append("")
        for note in notes:
            if note not in all_notes:
                all_notes.append(note)

    out.append(RULE_LINE)
    out.append("Notes (apply to every scene above):")
    out.extend(all_notes)
    out.append("")

    output.write_text("\n".join(out), encoding="utf-8")
    print(f"已写入 {output}（{len(parsed)} 个场景"
          + (f"，缺报告：{', '.join(missing)}" if missing else "") + "）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
