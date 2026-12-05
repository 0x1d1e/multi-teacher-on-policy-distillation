#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: scripts/pmopd-followups.bash CACHE --cache-sha256 DIGEST [--root DIR] [--check]' \
        'Uses the pinned P-MOPD teacher cache and writes under DIR/followups (default DIR: runs/pmopd-v1).' \
        'Both seeds (37 and 43) run stock MOPD at 6 steps, combined .05/.05 at 6 steps, and combined .005/.005 at 12 steps.' \
        '--check validates the cache, CLI, and any existing follow-up manifests without launching training or evaluation.'
}

fail() { printf 'pmopd-followups: %s\n' "$*" >&2; exit 1; }
exists() { [[ -e $1 || -L $1 ]]; }

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi
cache=$1
shift
root=
cache_sha256=
check=false
while (($#)); do
    case $1 in
        --root|--cache-sha256)
            [[ $# -ge 2 ]] || fail "$1 requires a value"
            case $1 in
                --root) root=$2 ;;
                --cache-sha256) cache_sha256=${2,,} ;;
            esac
            shift 2 ;;
        --check) check=true; shift ;;
        *) fail "unknown argument: $1" ;;
    esac
done

readonly pinned_cache=3f5ace3a22f10092219d9374582d81068e679788a12f8c7f106ca8338a560e00
[[ $cache_sha256 == "$pinned_cache" ]] || fail "pass --cache-sha256 $pinned_cache"

# Resolve caller paths before entering the checkout so the model and adapter paths match the pilot.
caller=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
pilot_root="$PWD/runs/pmopd-v1"
if [[ -z $root ]]; then
    root=$pilot_root
elif [[ $root != /* ]]; then
    root="$caller/$root"
fi
root="${root%/}/followups"
[[ $cache == /* ]] || cache="$caller/$cache"
python=${PMOPD_PYTHON:-.venv/bin/python}
revision=f382538cba9c99c6706a608e91c567c7b530b751
common=(--model "$PWD/runs/models/snapshots/$revision" --revision "$revision"
        --quantization 4bit --device cuda --local-files-only --max-tokens 768 --max-turns 8 --max-seconds 45)
start=runs/lfm3-sft-v1/adapter
teachers=(--teacher coding=runs/lfm3-specialist-coding-v1/adapter
          --teacher debugging=runs/lfm3-specialist-debugging-v1/adapter
          --teacher commands=runs/lfm3-specialist-commands-v1/adapter)
seeds=(37 43)
arms=(mopd-6 combined-6 combined-low-12)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

# Keep experiment Python and any sandbox children within the same CPU allocation.
cpus=$("$python" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:12])))')
taskset --pid --cpu-list "$cpus" "$$" >/dev/null

if ! "$check"; then
    # The pilot locks its own file, while other GPU phases use the archived job PIDs.
    exec {lock_fd}<"$PWD/scripts/pmopd-pilot.bash"
    flock --nonblock "$lock_fd" || fail 'another P-MOPD runner holds the GPU lock'
    for job in standard matrix harbor-matched; do
        pid_file="$pilot_root/$job.pid"
        [[ -r $pid_file ]] || continue
        read -r pid < "$pid_file" || true
        [[ ${pid:-} =~ ^[1-9][0-9]*$ ]] || continue
        state=$(ps -o state= -p "$pid" || true)
        [[ -z $state || $state == *Z* ]] || fail "$job job PID $pid is still active"
    done
fi

[[ -f $cache && -r $cache && -s $cache ]] || fail "expected a readable, nonempty cache file: $cache"
actual_sha256=$(sha256sum < "$cache")
actual_sha256=${actual_sha256%% *}
[[ $actual_sha256 == "$cache_sha256" ]] || fail "cache SHA-256 mismatch for $cache (found $actual_sha256)"
help=$("$python" -m mopd.experiments onpolicy-distill --help)
for option in platonic-cache platonic-cache-sha256 alignment-weight jepa-weight; do
    [[ $help == *"--$option"* ]] || fail "onpolicy-distill lacks --$option; install the pinned P-MOPD training CLI"
done
"$python" -c 'import sys; from mopd.pmopd_cache import load_cache; load_cache(sys.argv[1])' "$cache"

stage_commands() {
    local arm=$1 seed=$2 steps=6 weight=.05
    local -a aux=()
    if [[ $arm == combined-low-12 ]]; then
        steps=12
        weight=.005
    fi
    if [[ $arm != mopd-6 ]]; then
        aux=(--platonic-cache "$cache" --platonic-cache-sha256 "$cache_sha256"
             --alignment-weight "$weight" --jepa-weight "$weight")
    fi
    train_dir="$root/$arm-s$seed"
    dev_dir="$train_dir-dev"
    train=(onpolicy-distill --run-dir "$train_dir" "${common[@]}" --adapter "$start"
           --split train --seed "$seed" --limit 12 --steps "$steps" --learning-rate 2e-5 --chunk-tokens 96
           --temperature .2 --kl reverse --teacher-routing domain "${teachers[@]}" "${aux[@]}")
    dev=(evaluate --run-dir "$dev_dir" "${common[@]}" --adapter "$train_dir/adapter"
         --split dev --seed 37 --limit 16 --temperature 0 --policy pass@1)
}

validate() { "$python" -m mopd.pmopd_report --validate-run "$@"; }

# Preflight the whole plan before creating any output. Reuse only validated, completed stages.
if exists "$root" && [[ ! -d $root || -L $root ]]; then
    fail "expected a follow-up directory at $root"
fi
for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        stage_commands "$arm" "$seed"
        [[ ! -L $train_dir && ! -L $dev_dir ]] || fail "run paths must be local directories: $train_dir and $dev_dir"
        validate --if-present "${train[@]}"
        if exists "$dev_dir" && ! exists "$train_dir"; then
            fail "$dev_dir exists without its training run $train_dir"
        fi
        validate --if-present "${dev[@]}"
    done
done
if "$check"; then
    printf 'P-MOPD follow-up preflight passed (CPUs %s, CUDA device 0, six training and six dev runs under %s).\n' "$cpus" "$root"
    exit 0
fi

for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        stage_commands "$arm" "$seed"
        if ! exists "$train_dir"; then "$python" -m mopd.experiments "${train[@]}"; fi
        validate "${train[@]}"
        if ! exists "$dev_dir"; then "$python" -m mopd.experiments "${dev[@]}"; fi
        validate "${dev[@]}"
    done
done
