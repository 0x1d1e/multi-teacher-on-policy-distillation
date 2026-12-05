#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: scripts/pmopd-pilot.bash CACHE [--cache-sha256 DIGEST] [--root DIR] [--arm ARM]... [--seed 37|43]... [--check] [--train-smoke]' \
        '--cache-sha256 is required for every cache arm and must match the cache file.' \
        'Default root: runs/pmopd-v1. Default seeds: 37 and 43.' \
        'Default arms: compute, alignment, jepa, combined, shuffle-alignment, shuffle-jepa.' \
        'Select --arm mopd to run or validate the stock baseline. Use - as CACHE for stock-only runs.' \
        '--check validates the CLI and existing runs without launching training or evaluation.' \
        '--train-smoke runs one training update under DIR/train-smoke. Defaults to combined, seed 37.'
}

fail() { printf 'pmopd-pilot: %s\n' "$*" >&2; exit 1; }

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi
cache=$1
shift
root=
cache_sha256=
arms=()
seeds=()
check=false
smoke=false
while (($#)); do
    case $1 in
        --arm|--seed|--root|--cache-sha256)
            [[ $# -ge 2 ]] || fail "$1 requires a value"
            case $1 in
                --arm)
                    case $2 in
                        compute|alignment|jepa|combined|shuffle-alignment|shuffle-jepa|mopd) arms+=("$2") ;;
                        *) fail "unknown arm: $2" ;;
                    esac ;;
                --seed)
                    [[ $2 == 37 || $2 == 43 ]] || fail "unsupported training seed: $2"
                    seeds+=("$2") ;;
                --root) root=$2 ;;
                --cache-sha256) cache_sha256=$2 ;;
            esac
            shift 2 ;;
        --check) check=true; shift ;;
        --train-smoke) smoke=true; shift ;;
        *) fail "unknown argument: $1" ;;
    esac
done
if "$smoke"; then
    if ((${#arms[@]} == 0)); then arms=(combined); fi
    if ((${#seeds[@]} == 0)); then seeds=(37); fi
else
    if ((${#arms[@]} == 0)); then arms=(compute alignment jepa combined shuffle-alignment shuffle-jepa); fi
    if ((${#seeds[@]} == 0)); then seeds=(37 43); fi
fi

# Resolve user-supplied paths from the invocation directory.
caller=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -z $root ]]; then
    root=runs/pmopd-v1
elif [[ $root != /* ]]; then
    root="$caller/$root"
fi
if "$smoke"; then root="$root/train-smoke"; fi
if [[ $cache != - && $cache != /* ]]; then cache="$caller/$cache"; fi
python=${PMOPD_PYTHON:-.venv/bin/python}
revision=f382538cba9c99c6706a608e91c567c7b530b751
model="$PWD/runs/models/snapshots/$revision"
start=runs/lfm3-sft-v1/adapter
common=(--model "$model" --revision "$revision" --quantization 4bit --device cuda --local-files-only
        --max-tokens 768 --max-turns 8 --max-seconds 45)
teachers=(--teacher coding=runs/lfm3-specialist-coding-v1/adapter
          --teacher debugging=runs/lfm3-specialist-debugging-v1/adapter
          --teacher commands=runs/lfm3-specialist-commands-v1/adapter)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# Pin the parent shell before invoking experiment Python. Its children inherit the mask,
# and the sandbox also uses that mask for the Docker container's cpuset.
cpus=$("$python" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:12])))')
taskset --pid --cpu-list "$cpus" "$$" >/dev/null
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

# One invocation per checkout, including across distinct output roots.
exec {lock_fd}<"$PWD/scripts/pmopd-pilot.bash"
flock --nonblock "$lock_fd" || fail 'another pilot from this checkout holds the GPU lock'

for arm in "${arms[@]}"; do
    [[ $arm == mopd ]] && continue
    [[ $cache_sha256 =~ ^[a-fA-F0-9]{64}$ ]] || fail 'cache arms require --cache-sha256 with a 64-digit hexadecimal digest'
    cache_sha256=${cache_sha256,,}
    [[ -r $cache && -s $cache && -f $cache ]] || fail "expected a readable, nonempty cache file: $cache"
    actual_sha256=$(sha256sum < "$cache")
    actual_sha256=${actual_sha256%% *}
    [[ $actual_sha256 == "$cache_sha256" ]] || fail "cache SHA-256 mismatch for $cache (expected $cache_sha256, found $actual_sha256)"
    help=$("$python" -m mopd.experiments onpolicy-distill --help)
    for option in platonic-cache platonic-cache-sha256 alignment-weight jepa-weight shuffle-alignment shuffle-jepa; do
        [[ $help == *"--$option"* ]] || fail "onpolicy-distill lacks --$option; install the pinned P-MOPD training CLI"
    done
    "$python" -c 'import sys; from mopd.pmopd_cache import load_cache; load_cache(sys.argv[1])' "$cache"
    break
done

stage_commands() {
    local arm=$1 seed=$2 alignment=0 jepa=0 limit=12 steps=12
    local -a aux=() shuffle=()
    if "$smoke"; then limit=3; steps=1; fi
    case $arm in
        alignment) alignment=.05 ;;
        jepa) jepa=.05 ;;
        combined) alignment=.05; jepa=.05 ;;
        shuffle-alignment) alignment=.05; shuffle=(--shuffle-alignment) ;;
        shuffle-jepa) jepa=.05; shuffle=(--shuffle-jepa) ;;
    esac
    if [[ $arm != mopd ]]; then
        aux=(--platonic-cache "$cache" --platonic-cache-sha256 "$cache_sha256"
             --alignment-weight "$alignment" --jepa-weight "$jepa" "${shuffle[@]}")
    fi
    train_dir="$root/$arm-s$seed"
    dev_dir="$train_dir-dev"
    train=(onpolicy-distill --run-dir "$train_dir" "${common[@]}" --adapter "$start"
           --split train --seed "$seed" --limit "$limit" --steps "$steps" --learning-rate 2e-5 --chunk-tokens 96
           --temperature .2 --kl reverse --teacher-routing domain "${teachers[@]}" "${aux[@]}")
    dev=(evaluate --run-dir "$dev_dir" "${common[@]}" --adapter "$train_dir/adapter"
         --split dev --seed 37 --limit 16 --temperature 0 --policy pass@1)
}

exists() { [[ -e $1 || -L $1 ]]; }
validate() { "$python" -m mopd.pmopd_report --validate-run "$@"; }

# Preflight every selected directory before launching a new stage.
for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        stage_commands "$arm" "$seed"
        validate --if-present "${train[@]}"
        if "$smoke"; then continue; fi
        if exists "$dev_dir" && ! exists "$train_dir"; then
            fail "$dev_dir exists without its training run $train_dir"
        fi
        validate --if-present "${dev[@]}"
    done
done
if "$check"; then
    printf 'P-MOPD preflight passed (CPUs %s, CUDA device 0).\n' "$cpus"
    exit 0
fi

# The stock baseline was started outside this runner and does not hold its lock.
if [[ -r runs/pmopd-v1/standard.pid ]]; then
    read -r baseline_pid < runs/pmopd-v1/standard.pid || true
    if [[ ${baseline_pid:-} =~ ^[1-9][0-9]*$ ]]; then
        baseline_state=$(ps -o state= -p "$baseline_pid" || true)
        [[ -z $baseline_state || $baseline_state == *Z* ]] || fail "stock baseline PID $baseline_pid is still running"
    fi
fi

for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        stage_commands "$arm" "$seed"
        if ! exists "$train_dir"; then "$python" -m mopd.experiments "${train[@]}"; fi
        validate "${train[@]}"
        if "$smoke"; then continue; fi
        if ! exists "$dev_dir"; then "$python" -m mopd.experiments "${dev[@]}"; fi
        validate "${dev[@]}"
    done
done
