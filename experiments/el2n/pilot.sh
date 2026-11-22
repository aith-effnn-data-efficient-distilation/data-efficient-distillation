#!/usr/bin/env bash
# Usage: bash experiments/el2n/pilot.sh {4096|8192|full} NEW_OUTPUT_DIRECTORY [42|43]
set -eu
cd "$(dirname "$0")/../.."

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^(full|[1-9][0-9]*)$ || ! ${3:-42} =~ ^(42|43)$ ]]; then
  echo "Usage: $0 SIZE_OR_full NEW_OUTPUT_DIRECTORY [42|43]" >&2
  exit 2
fi
size=$1
output=$2
seeds=(42 43)
if [[ $# == 3 ]]; then
  seeds=("$3")
fi
mkdir -p "$(dirname "$output")"
mkdir "$output"

venv_dir=$(mktemp -d)
trap 'rm -rf "$venv_dir"' EXIT
python -m venv --without-pip "$venv_dir"
python -m pip --python "$venv_dir/bin/python" install --no-deps --require-hashes \
  --only-binary=:all: -r env/kaggle.lock.txt
python -m pip --python "$venv_dir/bin/python" check

export CUDA_VISIBLE_DEVICES=0
python_bin="$venv_dir/bin/python"
train_cache="$venv_dir/train"
"$python_bin" -m experiments.el2n.series --prefetch "$train_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
input=(--cached-train "$train_cache")
if [[ $size != full ]]; then
  input+=(--limit "$size" --cohort-seed 2026)
fi

run_series() {
  local attempt=$1
  shift
  local seed method pair
  local methods
  for seed in "${seeds[@]}"; do
    methods=(random el2n)
    if [[ $seed == 43 ]]; then
      methods=(el2n random)
    fi
    pair="$output/$attempt/seed-$seed"
    for method in "${methods[@]}"; do
      "$python_bin" -m experiments.el2n.run --method "$method" --seed "$seed" \
        "${input[@]}" "$@" --output "$pair/$method" || return $?
    done
    "$python_bin" -m experiments.el2n.series --pair "$pair" --train-cache "$train_cache" || return $?
  done
}

if run_series initial; then
  exit 0
else
  status=$?
fi
if [[ $status == 75 ]]; then
  echo "Retrying seed(s) ${seeds[*]} with batch size 8 after CUDA OOM" >&2
  run_series batch-8 --batch-size 8
else
  exit "$status"
fi
