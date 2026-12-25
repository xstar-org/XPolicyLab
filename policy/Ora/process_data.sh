#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$1/$3/$4" == RoboDojo/arx_x5/ee ]]
export PYTHONPATH="$PWD/../..:${PYTHONPATH:-}"
args=()
if [[ -n "${5:-}" ]]; then args+=(--limit "$5"); fi
python -m XPolicyLab.policy.Ora.data "${ORA_TRAIN_ROOT:?Set ORA_TRAIN_ROOT to training HDF5 files}" "data/$1-$2-$3-$4.json" "${args[@]}"
