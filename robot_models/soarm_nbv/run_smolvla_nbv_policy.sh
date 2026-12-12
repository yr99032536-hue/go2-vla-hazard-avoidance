#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/nbv/checkpoint [runner arguments...]" >&2
  exit 2
fi

policy_path="$1"
shift
if [[ ! -d "$policy_path" ]]; then
  echo "Checkpoint directory not found: $policy_path" >&2
  exit 1
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/paths.sh"
exec "$LEROBOT_PYTHON" \
  "$script_dir/smolvla_nbv_policy_runner.py" \
  --policy-path "$policy_path" "$@"
