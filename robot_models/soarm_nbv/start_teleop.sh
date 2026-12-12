#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/paths.sh"
exec "$LEROBOT_PYTHON" "$script_dir/leader_teleop_bridge.py" \
  --leader-port "${LEADER_PORT:-/dev/ttyACM0}" --leader-type so101_leader \
  --leader-id "${LEADER_ID:-teleop_leader_v1}" --action-port 5556 --fps 60 --alpha 1.0 "$@"
