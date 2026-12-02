#!/usr/bin/env bash
# Copy the custom segmentation trainers into the nnunetv2 (2.6.4) package of the active environment.
set -euo pipefail
DST=$(python -c "import nnunetv2, os; print(os.path.join(os.path.dirname(nnunetv2.__file__), 'training', 'nnUNetTrainer', 'variants', 'network_architecture'))")
python -c "import nnunetv2, importlib.metadata as m; v=m.version('nnunetv2'); assert v=='2.6.4', f'expected nnunetv2 2.6.4, found {v}'"
cp "$(dirname "$0")"/custom_trainers/*.py "$DST"/
echo "installed $(ls "$(dirname "$0")"/custom_trainers/*.py | wc -l) trainers into $DST"
