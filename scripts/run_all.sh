#!/usr/bin/env bash
# Execute every notebook in order, in place, so committed outputs match the code.
#
#   scripts/run_all.sh              # all notebooks; needs PostgreSQL + .env
#   SKIP_DB=1 scripts/run_all.sh    # only the notebooks that run without a database
#   scripts/run_all.sh 04 05        # a subset, by prefix
#
# Uses the interpreter in $PYTHON (default: .venv/bin/python, else python3).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
fi

# Register this interpreter as the "python3" kernel inside its own prefix, so execution
# uses the project's environment rather than whichever python3 kernel Jupyter finds first.
"$PY" -m ipykernel install --sys-prefix --name python3 --display-name "Python 3" >/dev/null
export JUPYTER_PATH="$("$PY" -c 'import sys; print(sys.prefix)')/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"

DB_FREE=(00 02 04 05 07)   # 02 skips its write-back when SKIP_DB=1
ALL=(00 01 02 03 04 05 06 07)

if [[ $# -gt 0 ]]; then
  selected=("$@")
elif [[ "${SKIP_DB:-0}" == "1" ]]; then
  selected=("${DB_FREE[@]}")
else
  selected=("${ALL[@]}")
fi

for prefix in "${selected[@]}"; do
  nb=$(ls "${prefix}"-*.ipynb)
  echo "▶ $nb"
  start=$(date +%s)
  "$PY" -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.startup_timeout=300 \
    --ExecutePreprocessor.kernel_name=python3 "$nb"
  echo "  done in $(( $(date +%s) - start ))s"
done
