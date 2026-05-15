"""Lightweight TransFuser++ -> Chrono suspension integration helpers.

This module starts with log-only support. Later phases can add Chrono enable
and suspension command application without growing sensor_agent.py.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


WHEEL_ORDER = ("FL", "FR", "RL", "RR")
BASELINE_DAMPING = [3500.0, 3500.0, 4200.0, 4200.0]
BASELINE_STIFFNESS = [70000.0, 70000.0, 80000.0, 80000.0]
SUSPENSION_SCALES = {
    "soft": (0.65, 0.75),
    "baseline": (1.0, 1.0),
    "stiff": (1.45, 1.30),
}


def strtobool(value: Any) -> bool:
  return str(value).lower() in ("yes", "y", "true", "t", "1", "on")


def _as_float(value: Any) -> Optional[float]:
  try:
    result = float(value)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(result):
    return None
  return result


def _json_safe(value: Any) -> Any:
  if value is None:
    return None
  if isinstance(value, (str, bool, int)):
    return value
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, np.generic):
    return _json_safe(value.item())
  if isinstance(value, np.ndarray):
    return _json_safe(value.tolist())
  if hasattr(value, "detach"):
    try:
      return _json_safe(value.detach().cpu().numpy())
    except (AttributeError, RuntimeError, TypeError):
      return str(value)
  if isinstance(value, (list, tuple)):
    return [_json_safe(item) for item in value]
  if isinstance(value, dict):
    return {str(key): _json_safe(item) for key, item in value.items()}
  return str(value)


def _vector_to_list(vector: Any) -> Optional[list]:
  if vector is None:
    return None
  return [_as_float(getattr(vector, axis, None)) for axis in ("x", "y", "z")]


def _rotation_to_list(rotation: Any) -> Optional[list]:
  if rotation is None:
    return None
  return [_as_float(getattr(rotation, name, None)) for name in ("pitch", "yaw", "roll")]


def baseline_command() -> Dict[str, Any]:
  return suspension_command("baseline")


def suspension_command(controller_state: str) -> Dict[str, Any]:
  damping_scale, stiffness_scale = SUSPENSION_SCALES[controller_state]
  return {
      "wheel_order": WHEEL_ORDER,
      "phase": controller_state,
      "damping_scale": damping_scale,
      "stiffness_scale": stiffness_scale,
      "damping": [float(value) * damping_scale for value in BASELINE_DAMPING],
      "stiffness": [float(value) * stiffness_scale for value in BASELINE_STIFFNESS],
  }


def _checkpoints_array(pred_checkpoints: Any) -> Optional[np.ndarray]:
  if pred_checkpoints is None:
    return None
  if hasattr(pred_checkpoints, "detach"):
    try:
      pred_checkpoints = pred_checkpoints.detach().cpu().numpy()
    except (AttributeError, RuntimeError, TypeError):
      return None
  try:
    checkpoints = np.asarray(pred_checkpoints, dtype=float)
  except (TypeError, ValueError):
    return None
  if checkpoints.ndim != 2 or checkpoints.shape[0] < 2 or checkpoints.shape[1] < 2:
    return None
  checkpoints = checkpoints[:, :2]
  if not np.all(np.isfinite(checkpoints)):
    return None
  return checkpoints


def _curvature_score(pred_checkpoints: Any) -> Optional[float]:
  checkpoints = _checkpoints_array(pred_checkpoints)
  if checkpoints is None:
    return None
  segments = np.diff(checkpoints, axis=0)
  lengths = np.linalg.norm(segments, axis=1)
  valid_segments = segments[lengths > 1e-3]
  if len(valid_segments) < 2:
    return 0.0
  headings = np.unwrap(np.arctan2(valid_segments[:, 1], valid_segments[:, 0]))
  heading_delta = np.diff(headings)
  return float(np.max(np.abs(heading_delta)))


def compute_rule_suspension(speed: Any,
                            steer: Any,
                            brake: Any,
                            pred_target_speed_scalar: Any,
                            pred_checkpoints: Any) -> Dict[str, Any]:
  """Maps TransFuser++ outputs to a conservative soft/baseline/stiff command."""
  fallback = {
      "controller_state": "fallback",
      "curvature_score": None,
      "steer_score": None,
      "brake_score": None,
      "fallback_reason": None,
      "command": baseline_command(),
  }

  speed_value = _as_float(speed)
  steer_value = _as_float(steer)
  target_speed_value = _as_float(pred_target_speed_scalar)
  if isinstance(brake, bool):
    brake_value = 1.0 if brake else 0.0
  else:
    brake_value = _as_float(brake)

  if speed_value is None or speed_value < 0.0 or speed_value > 100.0:
    fallback["fallback_reason"] = "invalid_speed"
    return fallback
  if steer_value is None:
    fallback["fallback_reason"] = "invalid_steer"
    return fallback
  if brake_value is None:
    fallback["fallback_reason"] = "invalid_brake"
    return fallback
  if target_speed_value is None:
    fallback["fallback_reason"] = "invalid_pred_target_speed_scalar"
    return fallback

  curvature = _curvature_score(pred_checkpoints)
  if curvature is None:
    fallback["fallback_reason"] = "invalid_pred_checkpoints"
    return fallback

  steer_score = abs(steer_value)
  brake_component = max(0.0, min(1.0, brake_value))
  target_drop_score = max(0.0, speed_value - target_speed_value) / max(speed_value, 1.0)
  brake_score = max(brake_component, min(1.0, target_drop_score))

  if brake_score >= 0.25 or steer_score >= 0.18 or curvature >= 0.18:
    controller_state = "stiff"
  elif speed_value <= 4.0 and steer_score <= 0.05 and brake_score <= 0.02 and curvature <= 0.04:
    controller_state = "soft"
  else:
    controller_state = "baseline"

  return {
      "controller_state": controller_state,
      "curvature_score": curvature,
      "steer_score": float(steer_score),
      "brake_score": float(brake_score),
      "fallback_reason": None,
      "command": suspension_command(controller_state),
  }


class ChronoSuspensionBridge:
  """Environment-gated logger and future Chrono control bridge."""

  def __init__(self, route_index: Optional[str] = None):
    self.log_only = strtobool(os.environ.get("TFPP_CHRONO_LOG_ONLY", "0"))
    self.chrono_enable_requested = strtobool(os.environ.get("TFPP_CHRONO_ENABLE", "0"))
    self.baseline_control_requested = strtobool(os.environ.get("TFPP_CHRONO_BASELINE_CONTROL", "0"))
    self.rule_control_requested = strtobool(os.environ.get("TFPP_CHRONO_RULE_CONTROL", "0"))
    self.enabled = (self.log_only or self.chrono_enable_requested or self.baseline_control_requested
                    or self.rule_control_requested)
    self.max_apply_failures = int(os.environ.get("TFPP_CHRONO_MAX_APPLY_FAILURES", "5"))
    self.chrono_enable_attempted = False
    self.chrono_enable_success = False
    self.chrono_enable_error: Optional[str] = None
    self.suspension_apply_attempts = 0
    self.suspension_apply_failures = 0
    self.apply_failure_count = 0
    self.log_path: Optional[Path] = None
    self._file = None

    if not self.enabled:
      return

    log_dir = Path(os.environ.get("TFPP_CHRONO_LOG_DIR",
                                  "~/sim/e2e_models/logs/transfuserpp_chrono")).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    route_suffix = f"_{route_index}" if route_index is not None else ""
    self.log_path = log_dir / f"tfpp_chrono_log_{timestamp}{route_suffix}.jsonl"
    self._file = self.log_path.open("a", encoding="utf-8")
    self.write({
        "kind": "metadata",
        "mode": "rule_suspension" if self.rule_control_requested
                else "baseline_suspension" if self.baseline_control_requested
                else "chrono_enable_only" if self.chrono_enable_requested
                else "log_only",
        "enabled": True,
        "log_only": self.log_only,
        "chrono_enable_requested": self.chrono_enable_requested,
        "baseline_control_requested": self.baseline_control_requested,
        "rule_control_requested": self.rule_control_requested,
        "max_apply_failures": self.max_apply_failures,
        "baseline_command": baseline_command(),
        "soft_command": suspension_command("soft"),
        "stiff_command": suspension_command("stiff"),
        "route_index": route_index,
        "created_at": timestamp,
    })
    print(f"[tfpp_chrono] bridge enabled: {self.log_path}")

  def close(self) -> None:
    if self._file is not None:
      self._file.close()
      self._file = None

  def write(self, record: Dict[str, Any]) -> None:
    if self._file is None:
      return
    try:
      self._file.write(json.dumps(_json_safe(record), sort_keys=True) + "\n")
      self._file.flush()
    except Exception as exc:  # pylint: disable=broad-except
      print(f"[tfpp_chrono] failed to write log record: {exc}")

  def get_ego_state(self, ego_vehicle: Any) -> Dict[str, Any]:
    if ego_vehicle is None:
      return {"ego_state_available": False, "ego_state_error": "ego_vehicle is None"}
    try:
      transform = ego_vehicle.get_transform()
      velocity = ego_vehicle.get_velocity()
      angular_velocity = ego_vehicle.get_angular_velocity()
      return {
          "ego_state_available": True,
          "ego_location": _vector_to_list(transform.location),
          "ego_rotation": _rotation_to_list(transform.rotation),
          "ego_velocity": _vector_to_list(velocity),
          "ego_angular_velocity": _vector_to_list(angular_velocity),
      }
    except Exception as exc:  # pylint: disable=broad-except
      return {"ego_state_available": False, "ego_state_error": str(exc)}

  def chrono_config(self) -> Dict[str, Any]:
    data_root = Path(os.environ.get(
        "TFPP_CHRONO_DATA_ROOT",
        "~/sim/carla-0.9.15/Build/chrono-install/share/chrono/data/vehicle")).expanduser()
    base_path = str(data_root)
    if not base_path.endswith(os.sep):
      base_path += os.sep
    return {
        "max_substeps": int(os.environ.get("TFPP_CHRONO_MAX_SUBSTEPS", "5000")),
        "max_substep_delta_time": float(os.environ.get("TFPP_CHRONO_MAX_SUBSTEP_DELTA_TIME", "0.002")),
        "vehicle_json": os.environ.get("TFPP_CHRONO_VEHICLE_JSON", "sedan/vehicle/Sedan_Vehicle.json"),
        "powertrain_json": os.environ.get("TFPP_CHRONO_POWERTRAIN_JSON",
                                          "sedan/powertrain/Sedan_SimpleMapPowertrain.json"),
        "tire_json": os.environ.get("TFPP_CHRONO_TIRE_JSON", "sedan/tire/Sedan_TMeasyTire.json"),
        "base_json_path": base_path,
    }

  def enable_chrono_if_needed(self, ego_vehicle: Any) -> bool:
    if not self.chrono_enable_requested or self.chrono_enable_attempted:
      return self.chrono_enable_success

    self.chrono_enable_attempted = True
    config = self.chrono_config()
    record = {
        "kind": "chrono_enable",
        "enabled": True,
        "success": False,
        "config": config,
    }

    if ego_vehicle is None:
      self.chrono_enable_error = "ego_vehicle is None"
      record["error"] = self.chrono_enable_error
      self.write(record)
      print(f"[tfpp_chrono] Chrono enable skipped: {self.chrono_enable_error}")
      return False

    try:
      ego_vehicle.enable_chrono_physics(
          config["max_substeps"],
          config["max_substep_delta_time"],
          config["vehicle_json"],
          config["powertrain_json"],
          config["tire_json"],
          config["base_json_path"])
      self.chrono_enable_success = True
      record["success"] = True
      print("[tfpp_chrono] Chrono physics enabled for ego vehicle")
    except Exception as exc:  # pylint: disable=broad-except
      self.chrono_enable_error = str(exc)
      record["error"] = self.chrono_enable_error
      print(f"[tfpp_chrono] failed to enable Chrono physics: {exc}")

    self.write(record)
    return self.chrono_enable_success

  def _suspension_result(self,
                         *,
                         mode: Optional[str],
                         controller_state: Optional[str],
                         applied: bool,
                         error: Optional[str],
                         command: Optional[Dict[str, Any]],
                         curvature_score: Optional[float] = None,
                         steer_score: Optional[float] = None,
                         brake_score: Optional[float] = None,
                         fallback_reason: Optional[str] = None) -> Dict[str, Any]:
    return {
        "suspension_mode": mode,
        "controller_state": controller_state,
        "curvature_score": curvature_score,
        "steer_score": steer_score,
        "brake_score": brake_score,
        "fallback_reason": fallback_reason,
        "suspension_applied": applied,
        "suspension_error": error,
        "damping_command": command.get("damping") if command else None,
        "stiffness_command": command.get("stiffness") if command else None,
        "suspension_wheel_order": command.get("wheel_order") if command else None,
        "apply_failure_count": self.apply_failure_count,
        "suspension_apply_attempts": self.suspension_apply_attempts,
        "suspension_apply_failures": self.suspension_apply_failures,
    }

  def apply_suspension_if_needed(self,
                                 ego_vehicle: Any,
                                 *,
                                 speed: Any = None,
                                 steer: Any = None,
                                 brake: Any = None,
                                 pred_target_speed_scalar: Any = None,
                                 pred_checkpoints: Any = None) -> Dict[str, Any]:
    rule_result = None
    if self.rule_control_requested:
      rule_result = compute_rule_suspension(
          speed=speed,
          steer=steer,
          brake=brake,
          pred_target_speed_scalar=pred_target_speed_scalar,
          pred_checkpoints=pred_checkpoints)
      command = rule_result["command"]
      mode = "rule_based"
      controller_state = rule_result["controller_state"]
      fallback_reason = rule_result["fallback_reason"]
    else:
      command = baseline_command()
      mode = "baseline"
      controller_state = "baseline"
      fallback_reason = None

    if not (self.rule_control_requested or self.baseline_control_requested):
      return self._suspension_result(
          mode=None,
          controller_state=None,
          applied=False,
          error=None,
          command=None)

    if self.apply_failure_count >= self.max_apply_failures:
      fallback_reason = fallback_reason or "max_apply_failures"
      result = self._suspension_result(
          mode=mode,
          controller_state="fallback",
          applied=False,
          error="suspension apply disabled after repeated failures",
          command=baseline_command(),
          curvature_score=rule_result.get("curvature_score") if rule_result else None,
          steer_score=rule_result.get("steer_score") if rule_result else None,
          brake_score=rule_result.get("brake_score") if rule_result else None,
          fallback_reason=fallback_reason)
      self.write({"kind": "suspension_apply", **result})
      return result

    self.suspension_apply_attempts += 1

    if ego_vehicle is None:
      error = "ego_vehicle is None"
      self.apply_failure_count += 1
      self.suspension_apply_failures += 1
      result = self._suspension_result(
          mode=mode,
          controller_state=controller_state,
          applied=False,
          error=error,
          command=command,
          curvature_score=rule_result.get("curvature_score") if rule_result else None,
          steer_score=rule_result.get("steer_score") if rule_result else None,
          brake_score=rule_result.get("brake_score") if rule_result else None,
          fallback_reason=fallback_reason)
      self.write({"kind": "suspension_apply", **result})
      return result

    if not hasattr(ego_vehicle, "apply_chrono_suspension_control"):
      error = "ego_vehicle has no apply_chrono_suspension_control"
      self.apply_failure_count += 1
      self.suspension_apply_failures += 1
      result = self._suspension_result(
          mode=mode,
          controller_state=controller_state,
          applied=False,
          error=error,
          command=command,
          curvature_score=rule_result.get("curvature_score") if rule_result else None,
          steer_score=rule_result.get("steer_score") if rule_result else None,
          brake_score=rule_result.get("brake_score") if rule_result else None,
          fallback_reason=fallback_reason)
      self.write({"kind": "suspension_apply", **result})
      return result

    try:
      ego_vehicle.apply_chrono_suspension_control(
          damping=command["damping"],
          stiffness=command["stiffness"])
      self.apply_failure_count = 0
      return self._suspension_result(
          mode=mode,
          controller_state=controller_state,
          applied=True,
          error=None,
          command=command,
          curvature_score=rule_result.get("curvature_score") if rule_result else None,
          steer_score=rule_result.get("steer_score") if rule_result else None,
          brake_score=rule_result.get("brake_score") if rule_result else None,
          fallback_reason=fallback_reason)
    except Exception as exc:  # pylint: disable=broad-except
      self.apply_failure_count += 1
      self.suspension_apply_failures += 1
      result = self._suspension_result(
          mode=mode,
          controller_state=controller_state,
          applied=False,
          error=str(exc),
          command=command,
          curvature_score=rule_result.get("curvature_score") if rule_result else None,
          steer_score=rule_result.get("steer_score") if rule_result else None,
          brake_score=rule_result.get("brake_score") if rule_result else None,
          fallback_reason=fallback_reason)
      self.write({"kind": "suspension_apply", **result})
      return result

  def log_tick(self,
               *,
               step: int,
               timestamp: Any,
               speed: Any,
               route_command: Any,
               pred_target_speed_scalar: Any,
               pred_checkpoints: Any,
               steer: Any,
               throttle: Any,
               brake: Any,
               control: Any,
               ego_vehicle: Any = None,
               extra: Optional[Dict[str, Any]] = None) -> None:
    if not self.enabled:
      return

    record = {
        "kind": "tick",
        "step": step,
        "timestamp": _as_float(timestamp),
        "speed": _as_float(speed),
        "route_command": _json_safe(route_command),
        "pred_target_speed_scalar": _as_float(pred_target_speed_scalar),
        "pred_checkpoints": _json_safe(pred_checkpoints),
        "steer": _as_float(steer),
        "throttle": _as_float(throttle),
        "brake": bool(brake),
        "control": {
            "steer": _as_float(getattr(control, "steer", None)),
            "throttle": _as_float(getattr(control, "throttle", None)),
            "brake": _as_float(getattr(control, "brake", None)),
        },
        "chrono_enabled": self.chrono_enable_requested,
        "chrono_enable_attempted": self.chrono_enable_attempted,
        "chrono_enable_success": self.chrono_enable_success,
        "chrono_enable_error": self.chrono_enable_error,
        "suspension_mode": None,
        "controller_state": None,
        "curvature_score": None,
        "steer_score": None,
        "brake_score": None,
        "fallback_reason": None,
        "suspension_applied": False,
        "suspension_error": None,
        "damping_command": None,
        "stiffness_command": None,
        "apply_failure_count": self.apply_failure_count,
        "roll": None,
        "pitch": None,
    }
    if extra:
      record.update(_json_safe(extra))
    ego_state = self.get_ego_state(ego_vehicle)
    rotation = ego_state.get("ego_rotation") if ego_state.get("ego_state_available") else None
    if rotation is not None:
      record["pitch"] = rotation[0]
      record["roll"] = rotation[2]
    record.update(ego_state)
    self.write(record)
