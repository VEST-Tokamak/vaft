#!/usr/bin/env bash
# Slurm worker. Submit homogeneous task lists (one line per array task).
set -euo pipefail

stage=$1
tasks=$2
root=$3
: "${SLURM_ARRAY_TASK_ID:?Run this worker as a Slurm array}"
: "${VAFT_2596_PYTHON:?Set the VAFT Python executable}"
: "${VAFT_2596_EFUND:?Set the EFUND executable}"
: "${VAFT_2596_EFIT:?Set the EFIT executable}"

export PYTHONPATH="$root/vaft"
threads=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
export NUMEXPR_NUM_THREADS=$threads

row=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$tasks")
read -r grid shot destination rmin rmax zmin zmax table <<< "$row"
case "$grid" in
    129x129|65x129|65x65) ;;
    *) printf 'Unknown grid in task list: %s\n' "$grid" >&2; exit 2 ;;
esac
if [[ "$destination" != "$root/"* || ! $rmin || ! $rmax || ! $zmin || ! $zmax ]]; then
    printf 'Invalid task: %s\n' "$row" >&2
    exit 2
fi
log="$root/logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

. "$root/vaft/workflow/efit_numerics/resolution_record_peak.sh"
trap record_peak EXIT

"$VAFT_2596_PYTHON" -c 'import pathlib, sys, vaft; assert pathlib.Path(vaft.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve())' "$root/vaft"
case "$stage" in
    tables)
        /usr/bin/time -v -o "$log.time" "$VAFT_2596_PYTHON" \
            "$root/vaft/workflow/efit_tables/regenerate_legacy_table.py" \
            --efund "$VAFT_2596_EFUND" --output "$destination" --nw "${grid%x*}" --nh "${grid#*x}" \
            --rleft="$rmin" --rright="$rmax" --zbotto="$zmin" --ztop="$zmax"
        ;;
    smoke|full)
        table=${table:-"$root/tables/$grid"}
        flags=()
        if [[ $stage == smoke ]]; then flags+=(--smoke); fi
        /usr/bin/time -v -o "$log.time" "$VAFT_2596_PYTHON" \
            "$root/vaft/workflow/efit_numerics/qualify_resolution.py" \
            --efit "$VAFT_2596_EFIT" --grid "$grid" --shot "$shot" --output "$destination" \
            --eddy "$root/input/filedb/omas/eddy/$shot/output/eddy.json.gz" \
            --table "$table" --domain "$rmin" "$rmax" "$zmin" "$zmax" "${flags[@]}"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
