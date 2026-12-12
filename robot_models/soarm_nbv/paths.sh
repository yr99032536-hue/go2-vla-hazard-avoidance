# Shared defaults for scripts under soarm_nbv. Source this file from Bash.
export ROBOT_MODELS_ROOT="${ROBOT_MODELS_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export GO2_DATA_ROOT="${GO2_DATA_ROOT:-$ROBOT_MODELS_ROOT/../data}"
if [[ -z "${LEROBOT_ENV:-}" ]]; then
    if [[ "${LEROBOT_PYTHON:-}" == /*/bin/* ]]; then
        LEROBOT_ENV="${LEROBOT_PYTHON%/bin/*}"
    elif [[ -x "$HOME/miniconda3/envs/lerobot/bin/python" ]]; then
        LEROBOT_ENV="$HOME/miniconda3/envs/lerobot"
    else
        LEROBOT_ENV="${VIRTUAL_ENV:-${CONDA_PREFIX:-$(dirname "$(dirname "$(command -v python3)")")}}"
    fi
fi
export LEROBOT_ENV
export LEROBOT_PYTHON="${LEROBOT_PYTHON:-$LEROBOT_ENV/bin/python}"
if [[ ! -x "$LEROBOT_PYTHON" && "$LEROBOT_PYTHON" == "$LEROBOT_ENV/bin/python" && -x "$LEROBOT_ENV/bin/python3" ]]; then
    export LEROBOT_PYTHON="$LEROBOT_ENV/bin/python3"
fi
export PYTHONPATH="$ROBOT_MODELS_ROOT${LEROBOT_SRC:+:$LEROBOT_SRC}${PYTHONPATH:+:$PYTHONPATH}"
