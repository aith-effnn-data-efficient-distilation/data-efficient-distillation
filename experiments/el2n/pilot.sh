#!/usr/bin/env bash
# Run in a fresh Kaggle T4 session with Internet enabled.
set -eu
cd "$(dirname "$0")/../.."

venv_dir=$(mktemp -d)
trap 'rm -rf "$venv_dir"' EXIT
python -m venv --without-pip "$venv_dir"
python -m pip --python "$venv_dir/bin/python" install --no-deps --require-hashes \
  --only-binary=:all: -r env/kaggle.lock.txt
python -m pip --python "$venv_dir/bin/python" check

export CUDA_VISIBLE_DEVICES=0
for method in random el2n; do
  "$venv_dir/bin/python" -m experiments.el2n.run --method "$method" --seed 42 --limit 256 \
    --output "/kaggle/working/el2n-pilot/seed-42/$method"
done
