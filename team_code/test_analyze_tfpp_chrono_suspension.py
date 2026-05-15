import json
import tempfile
import unittest
from pathlib import Path

from analyze_tfpp_chrono_suspension import load_result_summary, summarize_log


class AnalyzeTfppChronoSuspensionTest(unittest.TestCase):

  def test_summarize_log_skips_malformed_lines(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      log_path = Path(tmpdir) / "sample.jsonl"
      records = [
          {
              "kind": "metadata",
              "mode": "rule_suspension",
              "route_index": "debug_route0_05_15_16_48_39",
              "log_only": True,
              "chrono_enable_requested": True,
              "baseline_control_requested": False,
              "rule_control_requested": True,
          },
          {"kind": "chrono_enable", "success": True},
          {
              "kind": "tick",
              "step": 1,
              "controller_state": "soft",
              "suspension_mode": "rule_based",
              "suspension_apply_attempts": 1,
              "suspension_apply_failures": 0,
              "roll": 1.0,
              "pitch": -2.0,
              "speed": 3.0,
              "steer": -0.2,
              "control": {"brake": 0.0},
              "curvature_score": 0.01,
              "brake_score": 0.0,
              "meters_travelled": 0.15,
              "damping_command": [1, 2, 3, 4],
              "stiffness_command": [5, 6, 7, 8],
          },
          {
              "kind": "tick",
              "step": 2,
              "controller_state": "fallback",
              "fallback_reason": "invalid_speed",
              "suspension_mode": "rule_based",
              "suspension_apply_attempts": 2,
              "suspension_apply_failures": 1,
              "roll": -3.0,
              "pitch": 4.0,
              "speed": 5.0,
              "steer": 0.1,
              "control": {"brake": 1.0},
              "curvature_score": None,
              "brake_score": 1.0,
              "meters_travelled": 0.4,
              "damping_command": [1, 1, 1, 1],
              "stiffness_command": [2, 2, 2, 2],
          },
      ]
      with log_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(records[0]) + "\n")
        handle.write("this is not json\n")
        for record in records[1:]:
          handle.write(json.dumps(record) + "\n")

      summary = summarize_log(log_path)

    self.assertEqual(summary["mode"], "rule_suspension")
    self.assertEqual(summary["route_timestamp"], "debug_route0_05_15_16_48_39")
    self.assertEqual(summary["malformed_lines"], 1)
    self.assertEqual(summary["total_ticks"], 2)
    self.assertTrue(summary["chrono_enable_success"])
    self.assertEqual(summary["soft_count"], 1)
    self.assertEqual(summary["fallback_count"], 1)
    self.assertEqual(summary["suspension_apply_attempts"], 2)
    self.assertEqual(summary["suspension_apply_failures"], 1)
    self.assertAlmostEqual(summary["max_abs_roll"], 3.0)
    self.assertAlmostEqual(summary["avg_speed"], 4.0)

  def test_load_result_summary_matches_route_timestamp(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      result_path = Path(tmpdir) / "result.json"
      result = {
          "entry_status": "Finished",
          "_checkpoint": {
              "global_record": {
                  "status": "Failed",
                  "scores_mean": {
                      "score_composed": 10.0,
                      "score_route": 20.0,
                      "score_penalty": 0.5,
                  },
              },
              "records": [
                  {
                      "timestamp": "route0_05_15_16_48_39",
                      "route_id": "RouteScenario_09_rep0",
                      "status": "Failed",
                      "num_infractions": 1,
                      "scores": {
                          "score_composed": 24.5,
                          "score_route": 25.0,
                          "score_penalty": 0.98,
                      },
                      "meta": {"route_length": 100.0, "duration_game": 7.0},
                  }
              ],
          },
      }
      result_path.write_text(json.dumps(result), encoding="utf-8")

      summary = load_result_summary(result_path, "route0_05_15_16_48_39")

    self.assertEqual(summary["entry_status"], "Finished")
    self.assertEqual(summary["route_id"], "RouteScenario_09_rep0")
    self.assertEqual(summary["route_status"], "Failed")
    self.assertEqual(summary["route_score_composed"], 24.5)


if __name__ == "__main__":
  unittest.main()
