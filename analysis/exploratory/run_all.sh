#!/bin/sh
# Recompute every exploratory result from the raw records, then run the unit tests.
#
#   sh analysis/exploratory/run_all.sh            # about a minute
#   PYTHON=/path/to/venv/bin/python sh analysis/exploratory/run_all.sh
#
# The csv files and figures in the repository were produced with the versions pinned in
# tools/requirements-analysis.txt (Python 3.12, numpy 1.26.4, scipy 1.13.1, matplotlib
# 3.9.2). B3 runs as a dry run unless its records exist (b3_surprisal.py --score, author's machine).
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" - <<'PYCHECK'
import numpy, scipy, matplotlib
found = (numpy.__version__, scipy.__version__, matplotlib.__version__)
if found != ('1.26.4', '1.13.1', '3.9.2'):
    print('warning: numpy, scipy, matplotlib are', found, 'not the pinned 1.26.4, 1.13.1, 3.9.2;',
          'the last digits of some outputs may differ')
PYCHECK
"$PY" b1_anchor.py
"$PY" b2_moderation.py
"$PY" b4_dependence.py
"$PY" b3_surprisal.py --dry-run
"$PY" b3_surprisal.py --analyze
"$PY" make_tex.py
"$PY" -m unittest discover -s tests
