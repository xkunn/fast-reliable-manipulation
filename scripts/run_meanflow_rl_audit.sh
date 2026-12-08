#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/reinflow-audit
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
case "${1:-all}" in
    all)
        bash scripts/run_meanflow_python.sh plus -m scripts.meanflow_rl_parity
        bash scripts/run_meanflow_python.sh plus -m scripts.meanflow_rl_audit challenge >>"$out/challenge.log" 2>&1
        bash scripts/run_meanflow_python.sh standard -m scripts.meanflow_rl_audit standard >>"$out/standard.log" 2>&1
        ;;
    residual) ;;
    *) echo "Expected all or residual." >&2; exit 2 ;;
esac
bash scripts/run_meanflow_python.sh plus -m scripts.meanflow_rl_residual_audit challenge >>"$out/residual-challenge.log" 2>&1
bash scripts/run_meanflow_python.sh standard -m scripts.meanflow_rl_residual_audit standard >>"$out/residual-standard.log" 2>&1
