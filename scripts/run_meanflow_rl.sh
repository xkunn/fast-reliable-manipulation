#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "Usage: bash scripts/run_meanflow_rl.sh {paired|full|pilot|audit [all|residual]|diagnose [main|fixed|lanes|previous]}"
}

lock_run() {
    mkdir -p "$out"
    exec 9>"$out/$1.lock"
    flock -n 9
}

run() {
    local sim=$1 log=$2 module=$3
    shift 3
    bash scripts/run_meanflow_python.sh "$sim" -m "scripts.$module" "$@" >>"$out/$log.log" 2>&1
}

run_stages() {
    local module=$1 stage sim
    shift
    for stage in "${stages[@]}"; do
        sim=plus
        if [[ $stage == standard ]]; then sim=standard; fi
        run "$sim" "$prefix$stage" "$module" "$stage" "$@"
    done
}

stages=(train challenge standard)
prefix=""
case "${1:-pilot}" in
    -h|--help) usage; exit 0 ;;
    paired)
        out=outputs/reinflow-grpo
        lock_run run
        run_stages meanflow_grpo
        ;;
    full)
        out=outputs/reinflow-full
        mkdir -p "$out"
        for suite in standard plus; do
            for arm in grpo ppo; do
                run "$suite" "$suite-$arm" eval_meanflow_rl_full "$suite" "$arm"
            done
        done
        bash scripts/run_meanflow_python.sh standard -m scripts.report_meanflow_rl_full >"$out/report.log" 2>&1
        ;;
    pilot)
        out=outputs/reinflow-command-ppo
        lock_run pilot
        run_stages meanflow_rl --out "$out"
        bash scripts/run_meanflow_python.sh standard -m scripts.meanflow_rl_report "$out"
        ;;
    audit)
        out=outputs/reinflow-audit
        stages=(challenge standard)
        lock_run run
        case "${2:-all}" in
            all)
                bash scripts/run_meanflow_python.sh plus -m scripts.meanflow_rl_parity
                run_stages meanflow_rl_audit
                ;;
            residual) ;;
            *) usage >&2; exit 2 ;;
        esac
        prefix=residual-
        run_stages meanflow_rl_residual_audit
        ;;
    diagnose)
        out=outputs/reinflow-diagnosis
        case "${2:-main}" in
            main) args=() ;;
            fixed) args=(--fixed-scale); prefix=fixed- ;;
            lanes) args=(--fixed-lanes); prefix=lanes-; stages=(challenge standard) ;;
            previous) args=(--fixed-scale --previous); prefix=previous-; stages=(challenge standard) ;;
            *) usage >&2; exit 2 ;;
        esac
        lock_run "${prefix}run"
        run_stages meanflow_rl_diagnosis "${args[@]}"
        ;;
    *) usage >&2; exit 2 ;;
esac
