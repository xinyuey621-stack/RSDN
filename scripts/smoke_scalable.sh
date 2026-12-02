#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/rsdn-scalable-smoke.XXXXXX")"
trap 'rm -rf -- "$work_dir"' EXIT
rsdn_python="${RSDN_PYTHON:-python}"
"$rsdn_python" -m revision_rsdn.scalable_rsdn.run \
  --synthetic --dataset ogbl-collab --device cpu --cpu-threads 2 \
  --output "$work_dir/run" --cache-root "$work_dir/cache" \
  --dim 8 --position-dim 4 --diffusion-steps 1 \
  --walks-per-node 1 --walk-length 3 --walk-window 1 \
  --walk-chunk-nodes 16 --cooccurrence-shards 2 \
  --subgraph-size 6 --fanout 2 --transformer-layers 1 \
  --pretrain-epochs 1 --pretrain-batch-size 16 --identity-candidates 8 \
  --epochs 1 --main-batch-size 16 --main-pairs-per-node 1 \
  --contexts 2 --anchors 4 --candidate-count 4 --gan-warmup-steps 1 \
  --decoder-epochs 1 --decoder-batch-size 32 --eval-batch-size 64
"$rsdn_python" -m revision_rsdn.scalable_rsdn.test --run-dir "$work_dir/run" --device cpu
