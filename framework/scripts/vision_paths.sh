# Resolve paths without sourcing ROS or starting a process on the GPU.
FRAMEWORK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export FRAMEWORK_ROOT
ROS_HUMBLE_SETUP="${ROS_HUMBLE_SETUP:-/opt/ros/humble/setup.bash}"
export ROBOT_MODELS_ROOT="${ROBOT_MODELS_ROOT:-$(dirname "$FRAMEWORK_ROOT")/robot_models}"
export GO2_DATA_ROOT="${GO2_DATA_ROOT:-$(dirname "$FRAMEWORK_ROOT")/data}"
export ISAAC_ENV="${ISAAC_ENV:-$HOME/miniconda3/envs/isaacsim-5.1}"
export ISAAC_INTERFACE_ROOT="${ISAAC_INTERFACE_ROOT:-$FRAMEWORK_ROOT/install_isaac311/go2_active_slam_interfaces}"
export LEROBOT_PYTHON="${LEROBOT_PYTHON:-${LEROBOT_ENV:-$HOME/miniconda3/envs/lerobot}/bin/python}"
export GO2_POLICY_PATH="${GO2_POLICY_PATH:-$ROBOT_MODELS_ROOT/checkpoints/go2_flat/exported/policy.pt}"
export GO2_POLICY_SOURCE_CHECKPOINT="${GO2_POLICY_SOURCE_CHECKPOINT:-$ROBOT_MODELS_ROOT/checkpoints/go2_flat/model_12999.pt}"
export BINARY_TREE_SMOLVLA_POLICY_PATH="${BINARY_TREE_SMOLVLA_POLICY_PATH:-$ROBOT_MODELS_ROOT/checkpoints/hazard/pretrained_model}"

check_vision_paths() {
  local file missing=0
  local -a files=(
    "$ROS_HUMBLE_SETUP" "$FRAMEWORK_ROOT/install/setup.bash"
    "$ROBOT_MODELS_ROOT/src/sim/go2_soarm.py"
    "$ROBOT_MODELS_ROOT/src/sim/generate_binary_tree_hazard_map.py"
    "$ROBOT_MODELS_ROOT/src/sim/verify_go2_policy_abi.py"
    "$ROBOT_MODELS_ROOT/src/sim/run_active_slam_binary_tree_ros2.sh"
    "$ROBOT_MODELS_ROOT/assets/urdf/so101_7motor_reversed/go2_with_so101_7motor_reversed.urdf"
    "$GO2_POLICY_PATH" "$GO2_POLICY_SOURCE_CHECKPOINT"
  )
  if [[ "${BINARY_TREE_VLA_ARM_POLICY:-0}" == 1 ]]; then
    files+=("$ROBOT_MODELS_ROOT/soarm_nbv/smolvla_hazard_policy_runner.py" "$BINARY_TREE_SMOLVLA_POLICY_PATH/config.json")
  fi
  for file in "${files[@]}"; do
    if [[ ! -f "$file" ]]; then
      printf 'Missing file: %s\n' "$file" >&2
      missing=1
    fi
  done
  for file in "$ISAAC_INTERFACE_ROOT/lib/python3.11/site-packages" "$ISAAC_ENV/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib"; do
    if [[ ! -d "$file" ]]; then
      printf 'Missing directory: %s\n' "$file" >&2
      missing=1
    fi
  done
  if [[ ! -x "$ISAAC_ENV/bin/python" ]]; then
    printf 'Check ISAAC_ENV: %s\n' "$ISAAC_ENV" >&2
    missing=1
  fi
  if [[ "${BINARY_TREE_VLA_ARM_POLICY:-0}" == 1 || ( "${BINARY_TREE_MANUAL_ARM_TELEOP:-1}" == 1 && "${BINARY_TREE_COLLECT_NBV_TEACHER:-0}" != 1 ) ]]; then
    if ! command -v "$LEROBOT_PYTHON" >/dev/null; then
      printf 'Check LEROBOT_PYTHON: %s\n' "$LEROBOT_PYTHON" >&2
      missing=1
    fi
  fi
  if (( missing )); then
    printf 'See README.md for local paths.\n' >&2
    return 2
  fi
  printf 'Vision demo paths OK.\n'
}
