#!/bin/bash
# Run inside the folder made by scripts/prepare_test_eval.py. Linux x86_64, Python 3.13, one Tesla T4.
# Processes share the GPU, so the recorded times are not comparable with the Kaggle series.
# Arguments choose the seed pairs to run, 0 1 2 3 by default, so the series can be split between machines.
set -euo pipefail
[ $# -gt 0 ] || set -- 0 1 2 3
D=$(cd "$(dirname "$0")" && pwd)  # absolute, because every arm runs in its own temporary directory
python3 -m venv --without-pip "$D/venv"
PY="$D/venv/bin/python"
python3 -m pip --python "$PY" install --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r "$D/lock.txt"
"$PY" - "$D/config-0.json" <<'P'  # fill the cache once, before several processes need it
import json, sys
from huggingface_hub import hf_hub_download, snapshot_download
c = json.load(open(sys.argv[1]))
snapshot_download(c["model"], revision=c["model_revision"], allow_patterns=["*.json", "model.safetensors"])
for name in ("train_file", "validation_file"):
    hf_hub_download(c["dataset"], c[name], repo_type="dataset", revision=c["dataset_revision"])
P
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
# Keep the published Python runner unchanged. Bind each new shard to its actual input.
test_sum=$(cd "$D" && sha256sum test.json)
run_shard() {
  local i=$1
  cd "$D/out/$i"
  "$PY" -I -u "$D/test_eval.py" "$D/config-$i.json" "$PWD" "$D/saved-selections.json" > experiment.log 2>&1
  if [[ $(cd "$D" && sha256sum test.json) != "$test_sum" ]]; then
    echo "test.json changed during shard $i" >&2
    return 1
  fi
  {
    printf '%s\n' "$test_sum"
    sha256sum run.json full/*.json
  } > checksums.sha256
}

mkdir -p "$D/out"
for i in "$@"; do
  mkdir "$D/out/$i"  # refuse to mix a rerun with stale outputs
done
pids=()
for i in "$@"; do
  run_shard "$i" &
  pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit $code
