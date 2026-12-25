#!/usr/bin/env bash
set -euo pipefail
export ORA_SUITE=${1:?choose standard or memory}
case "$ORA_SUITE" in standard|memory) ;; *) exit 2 ;; esac
runner="$(cd "$(dirname "$0")" && pwd)"
cd "${ORA_ROOT:?set absolute Ora deployment root}/mf-eval"
export BASE="$PWD/suite"
export ORA_WEIGHTS="${ORA_WEIGHTS:-$PWD/ora114-24k}"
export ORA_NAME="${ORA_NAME:-ora-114-24k}"
export MEMROOT="${MEMROOT:-$ORA_WEIGHTS/memory600-v1}"
export ORA_DEPS="${ORA_DEPS:?set policy dependency directory}"
export F="${ORA_OUTPUT:-$ORA_WEIGHTS/$ORA_SUITE-${SLURM_JOB_ID:?set ORA_OUTPUT outside a job}}"
export RUN="$F/full"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ORA_CONTEXT=65536
test -s "$ORA_WEIGHTS/model.safetensors"
test -f "$BASE/tools/tune.py"
if [[ "$ORA_SUITE" == memory ]]; then
    python3 -B "$MEMROOT/inputs/memory-layout-repro/install.py"
fi
mkdir "$F"
export RD_BENCHMARK_DIR=$RUN JN_MEDIA=$RUN/media JN_GPUS=4
unset ORA_ADAPTER
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export VK_ICD_FILENAMES=$BASE/stage/nvidia_icd.json VK_DRIVER_FILES=$BASE/stage/nvidia_icd.json
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N
export PYTHONPATH="$PWD:$BASE:/opt/offlinevae"
mkdir -p "$RUN"
python3 "$BASE/tools/stage-ffmpeg.py"
exec python3 -u "$runner/run.py"
