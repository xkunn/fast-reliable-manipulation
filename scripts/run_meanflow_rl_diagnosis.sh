#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/reinflow-diagnosis
mkdir -p "$out"
stages=(train challenge standard)
case "${1:-main}" in
    main) args=(); prefix="" ;;
    fixed) args=(--fixed-scale); prefix="fixed-" ;;
    lanes) args=(--fixed-lanes); prefix="lanes-"; stages=(challenge standard) ;;
    previous) args=(--fixed-scale --previous); prefix="previous-"; stages=(challenge standard) ;;
    *) echo "Expected main, fixed, lanes or previous." >&2; exit 2 ;;
esac
exec 9>"$out/${prefix}run.lock"
flock -n 9
for stage in "${stages[@]}"; do
    sim=plus
    if [[ "$stage" == standard ]]; then sim=standard; fi
    bash scripts/run_meanflow_python.sh "$sim" -m scripts.meanflow_rl_diagnosis "$stage" "${args[@]}" >>"$out/${prefix}$stage.log" 2>&1
done
