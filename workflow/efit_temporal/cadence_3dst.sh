#!/usr/bin/env bash
set -euo pipefail
root=$1
tasks=$2
read -r shot box interval output <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$tasks")"
export PYTHONPATH="$root/vaft"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
log="$root/logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
. "$root/vaft/workflow/efit_numerics/resolution_record_peak.sh"
trap record_peak EXIT
/usr/bin/time -v -o "$log.time" "$HOME/.conda/envs/vaft/bin/python" \
    "$root/vaft/workflow/efit_temporal/qualify_468.py" "$root" "$shot" "$box" "$interval" "$output" \
    --efit "$HOME/opt/efit-bundle/bin/efit"
