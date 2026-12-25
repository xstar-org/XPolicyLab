#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$1/$3/$4" == RoboDojo/arx_x5/ee ]]
export PYTHONPATH="$PWD/.upstream/Ora/ora/models/tokenizers:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$6"
IFS=, read -ra devices <<< "$6"
exec python -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" --module XPolicyLab.policy.Ora.train \
  --base "${ORA_BASE:?Set ORA_BASE to the Ora-BF16 folder}" --index "data/$1-$2-$3-$4.json" \
  --seed "$5" --output "checkpoints/$1-$2-$3-$4-$5" "${@:7}"
