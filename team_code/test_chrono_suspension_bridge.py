import math
import unittest

from chrono_suspension_bridge import compute_rule_suspension


class ChronoSuspensionRuleTest(unittest.TestCase):

  def test_soft_low_speed_straight(self):
    result = compute_rule_suspension(
        speed=2.0,
        steer=0.0,
        brake=0.0,
        pred_target_speed_scalar=3.0,
        pred_checkpoints=[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    self.assertEqual(result["controller_state"], "soft")
    self.assertIsNone(result["fallback_reason"])
    self.assertEqual(result["command"]["phase"], "soft")

  def test_stiff_for_curvature(self):
    result = compute_rule_suspension(
        speed=6.0,
        steer=0.02,
        brake=0.0,
        pred_target_speed_scalar=7.0,
        pred_checkpoints=[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
    self.assertEqual(result["controller_state"], "stiff")
    self.assertGreater(result["curvature_score"], 0.18)
    self.assertEqual(result["command"]["phase"], "stiff")

  def test_stiff_for_brake_or_target_drop(self):
    result = compute_rule_suspension(
        speed=8.0,
        steer=0.0,
        brake=0.0,
        pred_target_speed_scalar=3.0,
        pred_checkpoints=[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    self.assertEqual(result["controller_state"], "stiff")
    self.assertGreaterEqual(result["brake_score"], 0.25)

  def test_fallback_for_invalid_checkpoint_shape(self):
    result = compute_rule_suspension(
        speed=2.0,
        steer=0.0,
        brake=0.0,
        pred_target_speed_scalar=3.0,
        pred_checkpoints=[0.0, 1.0])
    self.assertEqual(result["controller_state"], "fallback")
    self.assertEqual(result["fallback_reason"], "invalid_pred_checkpoints")
    self.assertEqual(result["command"]["phase"], "baseline")

  def test_fallback_for_nonfinite_input(self):
    result = compute_rule_suspension(
        speed=math.nan,
        steer=0.0,
        brake=0.0,
        pred_target_speed_scalar=3.0,
        pred_checkpoints=[[0.0, 0.0], [2.0, 0.0]])
    self.assertEqual(result["controller_state"], "fallback")
    self.assertEqual(result["fallback_reason"], "invalid_speed")
    self.assertEqual(result["command"]["phase"], "baseline")


if __name__ == "__main__":
  unittest.main()
