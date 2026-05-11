#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -m stiffness_copilot_mujoco.smoke
PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -m stiffness_copilot_mujoco.franka_smoke --robot panda
PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -m stiffness_copilot_mujoco.franka_smoke --robot fr3
PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -m stiffness_copilot_mujoco.joint_control_smoke --robot panda
PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -m stiffness_copilot_mujoco.joint_control_smoke --robot fr3
