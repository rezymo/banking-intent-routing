#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install --no-cache-dir --upgrade-strategy only-if-needed -r requirements.txt
python -m unittest discover -s tests -v
mkdir -p reports
timeout 55m python run.py 2> >(tee warnings.log >&2)
python - <<'PY' >reports/versions.txt
import platform
from importlib.metadata import version
print("Python", platform.python_version())
for _name in ("scikit-learn","numpy","scipy","pandas","matplotlib","threadpoolctl"):
    print(_name,version(_name))
PY
if grep -q ConvergenceWarning warnings.log; then
  echo >>README.md
  echo "Some fits reached the iteration limit. Treat the comparisons as provisional." >>README.md
fi
