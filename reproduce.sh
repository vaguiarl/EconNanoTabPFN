#!/bin/sh
# Run from a checkout with requirements installed in the activated environment.
set -eu
cd "$(dirname "$0")"
root=${ECON_DATA:-data}
export CES_DATA_ROOT="$root" QR_DATA_ROOT="$root"
python -m unittest discover -s tests -v
if [ "${1:-}" = "--retrain" ]; then
    python train.py --device cpu --threads 4
    python adaptive.py
    python placebo.py --fit --root "$root"
elif [ "$#" = 0 ]; then
    python placebo.py --root "$root"
else
    echo "Usage: ./reproduce.sh [--retrain]" >&2
    exit 2
fi
python evaluate.py --root "$root"
python controls.py
python sensitivity.py --root "$root"
python surfaces.py --root "$root"
python final_eval.py --root "$root"
python report.py
python final_report.py
