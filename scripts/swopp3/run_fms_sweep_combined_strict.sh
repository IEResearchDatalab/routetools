#!/bin/bash
# ── Strict FMS refinement for sweep_combined output ──
#
# Applies FMS to output/sweep_combined and writes output/sweep_combined_fms_strict.
# The input must hold CMA-ES routes: build it from runs of swopp3_run.py with
# --skip-fms, and copy their route_stage.json along, so that FMS runs once
# (swopp3_apply_fms.py refuses routes that FMS already refined, with exit
# code 3, and this script then stops instead of retrying).
# Automatically restarts if the process exits unexpectedly (non-zero exit code).
# Resume is built into swopp3_apply_fms.py: completed routes are skipped.
#
# Run in the background with:
#   nohup bash scripts/swopp3/run_fms_sweep_combined_strict.sh > output/sweep_combined_fms_strict.log 2>&1 &
#
# Monitor:
#   tail -f output/sweep_combined_fms_strict.log
#   cat output/fms_sweep_combined_strict.pid

set -euo pipefail

ROOTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOTDIR"

LOGFILE="output/sweep_combined_fms_strict.log"
PIDFILE="output/fms_sweep_combined_strict.pid"
INPUT_DIR="output/sweep_combined"
OUTPUT_DIR="output/sweep_combined_fms_strict"

# FMS parameters (matching RISE cost used in CMA-ES sweep)
# Both corridors used wind_pw=50, wave_pw=50
WIND_PW=50
WAVE_PW=50
TWS_LIMIT=20.0
HS_LIMIT=7.0

# ERA5 data paths
WIND_ATL="data/era5/era5_wind_atlantic_2024.nc"
WAVE_ATL="data/era5/era5_waves_atlantic_2024.nc"
WIND_PAC="data/era5/era5_wind_pacific_2024.nc"
WAVE_PAC="data/era5/era5_waves_pacific_2024.nc"

# Auto-restart configuration
MAX_RETRIES=20
RETRY_DELAY=60

echo "$BASHPID" > "$PIDFILE"

echo "============================================"
echo "Strict FMS sweep_combined runner started"
echo "Date:         $(date)"
echo "Host:         $(hostname)"
echo "PID:          $BASHPID"
echo "PID file:     $PIDFILE"
echo "Input:        $INPUT_DIR"
echo "Output:       $OUTPUT_DIR"
echo "Wind PW:      $WIND_PW"
echo "Wave PW:      $WAVE_PW"
echo "Wind limit:   $TWS_LIMIT"
echo "Wave limit:   $HS_LIMIT"
echo "Max retries:  $MAX_RETRIES"
echo "============================================"

# Validate data files
for f in "$WIND_ATL" "$WAVE_ATL" "$WIND_PAC" "$WAVE_PAC"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: Missing data file: $f" >&2
        exit 1
    fi
    # Late-December voyages need the next-year continuation next to each file
    # (e.g. era5_wind_atlantic_2025_01.nc); without it FMS would stop with a
    # weather-coverage error, so fail here instead of retrying.
    if ! compgen -G "${f/2024.nc/2025}*.nc" > /dev/null; then
        echo "ERROR: Missing January-2025 continuation for: $f" >&2
        exit 1
    fi
done
echo "All ERA5 data files present (2024 + January-2025 continuation)."

mkdir -p "$OUTPUT_DIR"

attempt=0
while (( attempt < MAX_RETRIES )); do
    attempt=$(( attempt + 1 ))
    echo ""
    echo "--- Attempt ${attempt}/${MAX_RETRIES}: $(date) ---"

    set +e
    uv run scripts/swopp3/swopp3_apply_fms.py \
        "$INPUT_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --wind-path-atlantic "$WIND_ATL" \
        --wave-path-atlantic "$WAVE_ATL" \
        --wind-path-pacific "$WIND_PAC" \
        --wave-path-pacific "$WAVE_PAC" \
        --tws-limit "$TWS_LIMIT" \
        --hs-limit "$HS_LIMIT" \
        --wind-penalty-weight "$WIND_PW" \
        --wave-penalty-weight "$WAVE_PW"
    exit_code=$?
    set -e

    if (( exit_code == 3 )); then
        # swopp3_apply_fms.py refused the folders' route stage
        # (route_stage.json): a retry would be refused too.
        echo "ERROR: ${INPUT_DIR} or ${OUTPUT_DIR} holds routes of the wrong stage; not retrying." >&2
        rm -f "$PIDFILE"
        exit 3
    fi

    if (( exit_code == 0 )); then
        echo ""
        echo "============================================"
        echo "Strict FMS completed successfully: $(date)"
        echo "Output: $OUTPUT_DIR"
        echo "============================================"
        rm -f "$PIDFILE"
        exit 0
    fi

    echo ""
    echo "WARNING: Strict FMS exited with code ${exit_code} at $(date)"
    if (( attempt < MAX_RETRIES )); then
        echo "Retrying in ${RETRY_DELAY}s (attempt ${attempt}/${MAX_RETRIES})..."
        sleep "$RETRY_DELAY"
    fi
done

echo ""
echo "ERROR: Strict FMS failed after ${MAX_RETRIES} attempts. Giving up."
rm -f "$PIDFILE"
exit 1
