#!/usr/bin/env bash
# One #2596 downstream operation per Slurm array element.
set -euo pipefail

tasks=$1
root=$2
: "${SLURM_ARRAY_TASK_ID:?Run this worker as a Slurm array}"
: "${VAFT_2596_PYTHON:?Set the VAFT Python executable}"
code="$root/vaft/workflow/efit_numerics"
export PYTHONPATH="$root/vaft"
threads=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
export NUMEXPR_NUM_THREADS=$threads

row=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$tasks")
read -r stage grid shot ms mode variant kinetic <<< "$row"
[[ "$grid" == 129x129 || "$grid" == 65x129 || "$grid" == 65x65 ]]
[[ "$shot" == 39916 || "$shot" == 42929 || "$shot" == 42962 ]]
log="$root/logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
. "$code/resolution_record_peak.sh"
trap record_peak EXIT

case "$stage" in
    stage) extra=(--inputs "$root/input") ;;
    chease|stability|gpec)
        : "${VAFT_2596_CHEASE:?Set the CHEASE executable}"
        extra=(--time-ms "$ms" --mode "$mode" --variant "$variant" --chease "$VAFT_2596_CHEASE")
        ;;
    neo|tglf)
        reference=${VAFT_2596_REFERENCE_PHYSICS:-"$root/physics"}
        extra=(--kinetic "$kinetic" --reference "$reference/$shot/129x129"
            --memory-mb "${SLURM_MEM_PER_NODE:?Submit with an explicit memory request}")
        ;;
    *) printf 'Unknown downstream stage: %s\n' "$stage" >&2; exit 2 ;;
esac

/usr/bin/time -v -o "$log.time" "$VAFT_2596_PYTHON" "$code/resolution_downstream.py" \
    "$stage" --shot "$shot" --case "$root/full/$shot/$grid" --output "$root/physics/$shot/$grid" "${extra[@]}"
