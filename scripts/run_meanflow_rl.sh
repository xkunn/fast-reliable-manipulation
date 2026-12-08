#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/reinflow-command-ppo
mkdir -p "$out"
exec 9>"$out/pilot.lock"
flock -n 9
for stage in train challenge standard; do
    sim=plus
    if [[ "$stage" == standard ]]; then sim=standard; fi
    bash scripts/run_meanflow_python.sh "$sim" -m scripts.meanflow_rl "$stage" --out "$out" >> "$out/$stage.log" 2>&1
done
bash scripts/run_meanflow_python.sh standard -m scripts.meanflow_rl_report "$out"
