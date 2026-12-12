#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/paths.sh"
exec "$LEROBOT_PYTHON" -m lerobot.scripts.lerobot_calibrate \
  --teleop.type=so101_leader --teleop.port="${LEADER_PORT:-/dev/ttyACM0}" \
  --teleop.id="${LEADER_ID:-teleop_leader_v1}" "$@"
