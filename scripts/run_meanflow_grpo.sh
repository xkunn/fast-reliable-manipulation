#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/reinflow-grpo
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
for stage in train challenge standard; do
    sim=plus
    if [[ "$stage" == standard ]]; then sim=standard; fi
    bash scripts/run_meanflow_python.sh "$sim" -m scripts.meanflow_grpo "$stage" >>"$out/$stage.log" 2>&1
done
