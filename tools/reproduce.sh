#!/bin/sh
# Regenerate every analysis output, Tables 2-4 and all figures from the stored
# raw records, in a scratch copy of the repository's tracked files, and compare
# the results with the committed versions. Nothing in the checkout is changed.
#
#   sh tools/reproduce.sh
#
# Needs Python 3.12 with NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.9.2
# (tools/requirements-analysis.txt). No model or GPU is needed.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/scopeshift-reproduce.XXXXXX")
mkdir -p "$work/repo" "$work/mpl"
(cd "$root" && git ls-files -z | xargs -0 tar cf -) | (cd "$work/repo" && tar xf -)
# Matplotlib defaults, so that a system-wide matplotlibrc cannot change the figures.
: > "$work/matplotlibrc"
export MATPLOTLIBRC="$work/matplotlibrc" MPLCONFIGDIR="$work/mpl"
start=$(date +%s)
cd "$work/repo"
# Experiment 2 first: its confirmation analysis checks that its equivalence bounds
# come from the frozen Experiment 1 result file (study1_bounds_sha256), which a
# rerun on another platform may rewrite with last-digit rounding differences.
for run in status_pilot status_dev120 status_confirm; do python3 study/src/analyze_status.py "$run" > /dev/null; done
for run in pilot confirm confirm_cpu; do python3 study/src/analyze.py "$run" > /dev/null; done
python3 study/src/report.py > /dev/null
python3 "$root/tools/compare_outputs.py" "$root" "$work/repo"
echo "elapsed: $(( $(date +%s) - start )) s; regenerated files are in $work/repo"
