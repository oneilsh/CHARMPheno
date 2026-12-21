#!/usr/bin/env bash
# Rebuild the 0181 bundle with the gene domain off. Run from the repo root.
set -euo pipefail
trap 'if [ "$?" -eq 0 ]; then echo PASS; else echo FAIL; fi' EXIT
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD/charmpheno${PYTHONPATH:+:$PYTHONPATH}"

base="$RUNS_DIR/0181-aou-mondo-labels-model-of-record"
run="$RUNS_DIR/0187-no-gene-bundle-rebuild"
for file in manifest.json model gated_pc_result.npz bundle_meta.json; do
  if [ ! -e "$base/$file" ]; then
    echo "Missing 0181 input: $base/$file" >&2
    exit 1
  fi
done
mkdir -p "$run"
cp -R "$base/manifest.json" "$base/model" "$base/gated_pc_result.npz" "$run/"
if ! make -C analysis/cloud dag-gated-readout ID=187 DGR_RUN_DIR="$run" \
    DGR_SPARK_CONF=spark.eventLog.enabled=false DGR_ARGS="--bundle-only" \
    > "$run/bundle_job_log.md" 2>&1; then
  echo "Bundle rebuild failed. See $run/bundle_job_log.md" >&2
  exit 1
fi
grep -E 'case-finding-cache (HIT|MISS)|\[readout\].*bundle (REBUILT|loaded|meta)' \
  "$run/bundle_job_log.md" || true

python3 - "$base/bundle_meta.json" "$run/bundle_meta.json" <<'PY'
import json
import sys
from pathlib import Path

from charmpheno.egress import EGRESS_FLOOR

base, rebuilt = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
matches = []


def count(value):
    return f"<{EGRESS_FLOOR}" if 0 < value < EGRESS_FLOOR else value


def row(field, a, b, equal):
    matches.append(equal)
    print(f"{field:<42} {str(a):>12} {str(b):>12}  {'match' if equal else 'DIFF'}")


def sizes(field, a, b):
    row(field, count(len(a)), count(len(b)), a == b)


def edges(pairs):
    return {node: set(parents) for node, parents in pairs}


print(f"{'bundle_meta field':<42} {'0181':>12} {'0187':>12}")
a, b = base["ledger"], rebuilt["ledger"]
for key in sorted(a.keys() | b.keys()):
    left, right = a.get(key), b.get(key)
    row(f"ledger.{key}",
        count(left) if type(left) is int else "present" if key in a else "missing",
        count(right) if type(right) is int else "present" if key in b else "missing",
        key in a and key in b and left == right)
for key in ("n_dag_nodes", "train_fg_docs", "test_fg_docs"):
    if key not in a and key not in b:
        row(f"ledger.{key}", "missing", "missing", False)

a, b = base["vocab_maps"], rebuilt["vocab_maps"]
row("vocab_maps (domains)", len(a), len(b), len(a) == len(b) == 3)
for domain, left, right in zip(("condition", "measurement", "drug"), a, b):
    sizes(f"vocab_maps.{domain}", left, right)
a, b = base["label_dag"], rebuilt["label_dag"]
row("label_dag (edges and roots)", count(len(a)), count(len(b)), a == b)

print("Fitted bridge (copied model with bundle names)")
sizes("parent_int", edges(base["parent_int"].items()), edges(rebuilt["parent_int"].items()))
for key in ("int2cid", "cid2int", "name_by_id"):
    sizes(key, base[key], rebuilt[key])
row("gene_receipt", "present" if "gene_receipt" in base else "absent",
    "present" if "gene_receipt" in rebuilt else "absent",
    "gene_receipt" not in base and "gene_receipt" not in rebuilt)
print("Total train/test documents are unverified. Bundle metadata reports foreground counts.")
sys.exit(0 if all(matches) else 1)
PY
