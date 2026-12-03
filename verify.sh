#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin="${PYTHON:-python3}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
cp -R verification/hodge "$scratch/hodge"

(
    cd "$scratch/hodge/v12"
    for witness in all18.npz dependent22_smoothable.npz; do
        "$python_bin" normal19.py "$witness"
        "$python_bin" ivhs_extra.py "$witness"
        "$python_bin" tangent_ivhs.py "$witness"
    done
    "$python_bin" geometry_audit.py
)
"$python_bin" verification/hodge/v12/audit_witness.py --replay "$scratch/hodge/v12"
