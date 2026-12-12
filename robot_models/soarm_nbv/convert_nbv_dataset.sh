#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 COLLECTED_SESSION_DIR DATASET_REPO_ID OUTPUT_DIR" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/paths.sh"
lerobot_env="$LEROBOT_ENV"
export LD_LIBRARY_PATH="$lerobot_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$LEROBOT_PYTHON" \
  "$script_dir/convert_to_lerobot.py" \
  --src "$1" \
  --repo-id "$2" \
  --out-dir "$3"
