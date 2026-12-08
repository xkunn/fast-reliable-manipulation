#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=outputs/reinflow-full
mkdir -p "$output"
for suite in standard plus; do
    for arm in grpo ppo; do
        bash scripts/run_meanflow_python.sh "$suite" -m scripts.eval_meanflow_rl_full "$suite" "$arm" >>"$output/$suite-$arm.log" 2>&1
    done
done
../.venv-vlanext/bin/python -m scripts.report_meanflow_rl_full >"$output/report.log" 2>&1
