#!/usr/bin/env python
"""Summarize TransFuser++ Chrono suspension JSONL logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOG_DIR = REPO_ROOT / "e2e_models" / "logs" / "transfuserpp_chrono"


def _as_number(value: Any) -> Optional[float]:
  if isinstance(value, bool):
    return 1.0 if value else 0.0
  try:
    result = float(value)
  except (TypeError, ValueError):
    return None
  return result if math.isfinite(result) else None


def _mean(values: Iterable[Any]) -> Optional[float]:
  numbers = [_as_number(value) for value in values]
  numbers = [value for value in numbers if value is not None]
  if not numbers:
    return None
  return sum(numbers) / len(numbers)


def _max_abs(values: Iterable[Any]) -> Optional[float]:
  numbers = [_as_number(value) for value in values]
  numbers = [abs(value) for value in numbers if value is not None]
  if not numbers:
    return None
  return max(numbers)


def _mean_abs(values: Iterable[Any]) -> Optional[float]:
  numbers = [_as_number(value) for value in values]
  numbers = [abs(value) for value in numbers if value is not None]
  if not numbers:
    return None
  return sum(numbers) / len(numbers)


def _fmt(value: Any, digits: int = 4) -> str:
  if value is None:
    return "NA"
  if isinstance(value, float):
    return f"{value:.{digits}g}"
  return str(value)


def iter_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], int]:
  records: List[Dict[str, Any]] = []
  malformed = 0
  with path.open("r", encoding="utf-8") as handle:
    for line in handle:
      line = line.strip()
      if not line:
        continue
      try:
        record = json.loads(line)
      except json.JSONDecodeError:
        malformed += 1
        continue
      if isinstance(record, dict):
        records.append(record)
      else:
        malformed += 1
  return records, malformed


def find_latest_log(log_dir: Path = DEFAULT_LOG_DIR) -> Path:
  candidates = sorted(log_dir.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)
  if not candidates:
    raise FileNotFoundError(f"no jsonl logs found in {log_dir}")
  return candidates[-1]


def _command_key(record: Dict[str, Any]) -> Tuple[Any, ...]:
  damping = tuple(record.get("damping_command") or [])
  stiffness = tuple(record.get("stiffness_command") or [])
  return (record.get("controller_state"), damping, stiffness)


def _route_timestamp(summary: Dict[str, Any]) -> Optional[str]:
  route_index = summary.get("route_index")
  if not isinstance(route_index, str):
    return None
  return route_index


def summarize_log(path: Path) -> Dict[str, Any]:
  records, malformed = iter_jsonl(path)
  metadata = [record for record in records if record.get("kind") == "metadata"]
  chrono = [record for record in records if record.get("kind") == "chrono_enable"]
  ticks = [record for record in records if record.get("kind") == "tick"]
  apply_records = [record for record in records if record.get("kind") == "suspension_apply"]
  meta = metadata[0] if metadata else {}

  state_counts = Counter(record.get("controller_state") for record in ticks)
  mode_counts = Counter(record.get("suspension_mode") for record in ticks)
  fallback_count = sum(1 for record in ticks
                       if record.get("controller_state") == "fallback" or record.get("fallback_reason"))
  fallback_reasons = Counter(record.get("fallback_reason") for record in ticks if record.get("fallback_reason"))
  distinct_commands = Counter(_command_key(record) for record in ticks)

  attempt_values = [record.get("suspension_apply_attempts") for record in ticks + apply_records]
  failure_values = [record.get("suspension_apply_failures") for record in ticks + apply_records]

  summary: Dict[str, Any] = {
      "log_path": str(path),
      "mode": meta.get("mode"),
      "route_index": meta.get("route_index"),
      "route_timestamp": None,
      "log_only": meta.get("log_only"),
      "chrono_enable_requested": meta.get("chrono_enable_requested"),
      "baseline_control_requested": meta.get("baseline_control_requested"),
      "rule_control_requested": meta.get("rule_control_requested"),
      "total_records": len(records),
      "malformed_lines": malformed,
      "total_ticks": len(ticks),
      "chrono_enable_success": any(record.get("success") is True for record in chrono),
      "suspension_apply_attempts": max([int(value) for value in attempt_values if _as_number(value) is not None],
                                       default=0),
      "suspension_apply_failures": max([int(value) for value in failure_values if _as_number(value) is not None],
                                       default=0),
      "distinct_command_states": sorted(str(state) for state in state_counts if state is not None),
      "soft_count": state_counts.get("soft", 0),
      "baseline_count": state_counts.get("baseline", 0),
      "stiff_count": state_counts.get("stiff", 0),
      "fallback_count": fallback_count,
      "fallback_reasons": dict(fallback_reasons),
      "suspension_modes": dict(mode_counts),
      "distinct_command_count": len(distinct_commands),
      "avg_abs_roll": _mean_abs(record.get("roll") for record in ticks),
      "max_abs_roll": _max_abs(record.get("roll") for record in ticks),
      "avg_abs_pitch": _mean_abs(record.get("pitch") for record in ticks),
      "max_abs_pitch": _max_abs(record.get("pitch") for record in ticks),
      "avg_speed": _mean(record.get("speed") for record in ticks),
      "max_speed": max([_as_number(record.get("speed")) for record in ticks
                        if _as_number(record.get("speed")) is not None], default=None),
      "avg_abs_steer": _mean_abs(record.get("steer") for record in ticks),
      "avg_brake": _mean(record.get("control", {}).get("brake", record.get("brake")) for record in ticks),
      "avg_curvature_score": _mean(record.get("curvature_score") for record in ticks),
      "max_curvature_score": max([_as_number(record.get("curvature_score")) for record in ticks
                                  if _as_number(record.get("curvature_score")) is not None], default=None),
      "avg_brake_score": _mean(record.get("brake_score") for record in ticks),
      "max_brake_score": max([_as_number(record.get("brake_score")) for record in ticks
                              if _as_number(record.get("brake_score")) is not None], default=None),
      "last_step": ticks[-1].get("step") if ticks else None,
      "last_meters_travelled": ticks[-1].get("meters_travelled") if ticks else None,
  }
  summary["route_timestamp"] = _route_timestamp(summary)
  return summary


def _find_record_for_route(result: Dict[str, Any], route_timestamp: Optional[str]) -> Optional[Dict[str, Any]]:
  records = result.get("_checkpoint", {}).get("records", [])
  if not isinstance(records, list):
    return None
  if route_timestamp:
    for record in records:
      if record.get("timestamp") == route_timestamp:
        return record
  return records[0] if len(records) == 1 else None


def load_result_summary(result_path: Path, route_timestamp: Optional[str]) -> Dict[str, Any]:
  with result_path.open("r", encoding="utf-8") as handle:
    result = json.load(handle)
  global_record = result.get("_checkpoint", {}).get("global_record", {})
  route_record = _find_record_for_route(result, route_timestamp)
  route_scores = route_record.get("scores", {}) if route_record else {}
  route_meta = route_record.get("meta", {}) if route_record else {}
  return {
      "result_path": str(result_path),
      "entry_status": result.get("entry_status"),
      "global_status": global_record.get("status"),
      "global_score_composed": global_record.get("scores_mean", {}).get("score_composed"),
      "global_score_route": global_record.get("scores_mean", {}).get("score_route"),
      "global_score_penalty": global_record.get("scores_mean", {}).get("score_penalty"),
      "route_timestamp": route_record.get("timestamp") if route_record else None,
      "route_id": route_record.get("route_id") if route_record else None,
      "route_status": route_record.get("status") if route_record else None,
      "route_score_composed": route_scores.get("score_composed"),
      "route_score_route": route_scores.get("score_route"),
      "route_score_penalty": route_scores.get("score_penalty"),
      "route_length": route_meta.get("route_length"),
      "route_duration_game": route_meta.get("duration_game"),
      "route_num_infractions": route_record.get("num_infractions") if route_record else None,
  }


def print_summary(summary: Dict[str, Any], result_summary: Optional[Dict[str, Any]] = None) -> None:
  print(f"log path: {summary['log_path']}")
  print(f"mode: {summary.get('mode')} route: {summary.get('route_index')}")
  print(
      "flags: "
      f"log_only={summary.get('log_only')} "
      f"chrono={summary.get('chrono_enable_requested')} "
      f"baseline={summary.get('baseline_control_requested')} "
      f"rule={summary.get('rule_control_requested')}")
  print(f"total ticks: {summary.get('total_ticks')} malformed lines: {summary.get('malformed_lines')}")
  print(f"chrono enable success: {summary.get('chrono_enable_success')}")
  print(
      "suspension apply: "
      f"attempts={summary.get('suspension_apply_attempts')} "
      f"failures={summary.get('suspension_apply_failures')} "
      f"fallbacks={summary.get('fallback_count')}")
  print(
      "states: "
      f"soft={summary.get('soft_count')} "
      f"baseline={summary.get('baseline_count')} "
      f"stiff={summary.get('stiff_count')} "
      f"distinct={','.join(summary.get('distinct_command_states') or [])}")
  print(f"suspension modes: {summary.get('suspension_modes')}")
  print(f"fallback reasons: {summary.get('fallback_reasons')}")
  print(
      "pose: "
      f"avg_abs_roll={_fmt(summary.get('avg_abs_roll'))} max_abs_roll={_fmt(summary.get('max_abs_roll'))} "
      f"avg_abs_pitch={_fmt(summary.get('avg_abs_pitch'))} max_abs_pitch={_fmt(summary.get('max_abs_pitch'))}")
  print(
      "driving: "
      f"avg_speed={_fmt(summary.get('avg_speed'))} max_speed={_fmt(summary.get('max_speed'))} "
      f"avg_abs_steer={_fmt(summary.get('avg_abs_steer'))} avg_brake={_fmt(summary.get('avg_brake'))}")
  print(
      "rule scores: "
      f"avg_curvature={_fmt(summary.get('avg_curvature_score'))} "
      f"max_curvature={_fmt(summary.get('max_curvature_score'))} "
      f"avg_brake_score={_fmt(summary.get('avg_brake_score'))} "
      f"max_brake_score={_fmt(summary.get('max_brake_score'))}")
  print(
      "last tick: "
      f"step={summary.get('last_step')} meters={_fmt(summary.get('last_meters_travelled'))}")
  if result_summary:
    print(f"result path: {result_summary.get('result_path')}")
    print(
        "route result: "
        f"entry={result_summary.get('entry_status')} "
        f"global={result_summary.get('global_status')} "
        f"route={result_summary.get('route_status')} "
        f"route_id={result_summary.get('route_id')}")
    print(
        "route scores: "
        f"composed={_fmt(result_summary.get('route_score_composed'))} "
        f"route={_fmt(result_summary.get('route_score_route'))} "
        f"penalty={_fmt(result_summary.get('route_score_penalty'))} "
        f"infractions={result_summary.get('route_num_infractions')}")


def write_csv(summaries: Sequence[Dict[str, Any]], csv_path: Path) -> None:
  csv_path.parent.mkdir(parents=True, exist_ok=True)
  fields = [
      "log_path", "mode", "route_index", "total_ticks", "malformed_lines", "chrono_enable_success",
      "suspension_apply_attempts", "suspension_apply_failures", "soft_count", "baseline_count",
      "stiff_count", "fallback_count", "avg_abs_roll", "max_abs_roll", "avg_abs_pitch", "max_abs_pitch",
      "avg_speed", "max_speed", "avg_abs_steer", "avg_brake", "avg_curvature_score", "max_curvature_score",
      "avg_brake_score", "max_brake_score", "last_step", "last_meters_travelled"
  ]
  with csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for summary in summaries:
      writer.writerow({field: summary.get(field) for field in fields})


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--log", action="append", type=Path, help="jsonl log path; may be repeated")
  parser.add_argument("--all", action="store_true", help="analyze every jsonl log in the log directory")
  parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="directory used for latest/all logs")
  parser.add_argument("--result", type=Path, help="optional leaderboard result.json")
  parser.add_argument(
      "--csv",
      nargs="?",
      const="auto",
      help="write CSV summary; optionally pass an output path")
  return parser.parse_args()


def resolve_logs(args: argparse.Namespace) -> List[Path]:
  if args.log:
    return [path.expanduser() for path in args.log]
  log_dir = args.log_dir.expanduser()
  if args.all:
    logs = sorted(log_dir.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)
    if not logs:
      raise FileNotFoundError(f"no jsonl logs found in {log_dir}")
    return logs
  return [find_latest_log(log_dir)]


def main() -> None:
  args = parse_args()
  logs = resolve_logs(args)
  summaries = []
  for index, log_path in enumerate(logs):
    if index:
      print()
    summary = summarize_log(log_path)
    summaries.append(summary)
    result_summary = None
    if args.result:
      result_summary = load_result_summary(args.result.expanduser(), summary.get("route_timestamp"))
    print_summary(summary, result_summary)

  if args.csv:
    if args.csv == "auto":
      csv_path = args.log_dir.expanduser() / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    else:
      csv_path = Path(args.csv).expanduser()
    write_csv(summaries, csv_path)
    print(f"\ncsv summary: {csv_path}")


if __name__ == "__main__":
  main()
