"""Recompute every stored analysis and compare it with study/results, allowing float rounding noise.

    python3 study/src/check_results.py                  # all six runs
    python3 study/src/check_results.py confirm pilot    # only these

`analyze.py --check` and `analyze_status.py --check` compare the JSON text byte
for byte. That is exact only on the machine and library build that wrote the
files: another BLAS, CPU or NumPy/SciPy release changes the last bits of some
floats and the byte check fails although no result changed. Measured:
with the pinned NumPy 1.26.4 / SciPy 1.13.1 on Linux the largest
difference is 9e-16; with NumPy 2.5.5 / SciPy 1.18.1 it is 1.2e-10, with every
category and every rounded report unchanged. Reported numbers have at most
three decimals, so ABS_TOL = 1e-9 leaves a margin of six orders of magnitude.

This script leaves the frozen analysis code untouched. It imports `analyze` from
the same modules and compares the recomputed result with the stored JSON:

* structure, keys, strings, booleans, nulls and integers must match exactly,
  so a changed classification, count, item list or sign is always a failure;
* floats must agree within REL_TOL relative or ABS_TOL absolute difference.

It also compares the Markdown reports (rounded numbers, as in the paper)
exactly. Exit status 0 means every run matches.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import analyze          # noqa: E402
import analyze_status   # noqa: E402

STUDY = SRC.parent
RESULTS = STUDY / 'results'
REL_TOL = 1e-9
ABS_TOL = 1e-9
RUNS = {
    'pilot': analyze, 'confirm': analyze, 'confirm_cpu': analyze,
    'status_pilot': analyze_status, 'status_dev120': analyze_status, 'status_confirm': analyze_status,
}


def compare(stored, fresh, path: str, problems: list[str], worst: list[float]) -> None:
    """Append a line to problems for every difference beyond rounding noise."""
    if isinstance(stored, float) or isinstance(fresh, float):
        if isinstance(stored, bool) or isinstance(fresh, bool) or not all(
                isinstance(v, (int, float)) for v in (stored, fresh)):
            problems.append(f'{path}: {stored!r} != {fresh!r}')
            return
        a, b = float(stored), float(fresh)
        if math.isnan(a) or math.isnan(b):
            if not (math.isnan(a) and math.isnan(b)):
                problems.append(f'{path}: {a!r} != {b!r}')
            return
        if not math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            problems.append(f'{path}: {a!r} != {b!r}')
        worst[0] = max(worst[0], abs(a - b))
    elif isinstance(stored, dict) and isinstance(fresh, dict):
        if stored.keys() != fresh.keys():
            problems.append(f'{path}: keys differ: {sorted(stored.keys() ^ fresh.keys())}')
        for key in stored.keys() & fresh.keys():
            compare(stored[key], fresh[key], f'{path}.{key}', problems, worst)
    elif isinstance(stored, list) and isinstance(fresh, list):
        if len(stored) != len(fresh):
            problems.append(f'{path}: length {len(stored)} != {len(fresh)}')
        for i, (a, b) in enumerate(zip(stored, fresh)):
            compare(a, b, f'{path}[{i}]', problems, worst)
    elif type(stored) is not type(fresh) or stored != fresh:
        problems.append(f'{path}: {stored!r} != {fresh!r}')


def check(run: str) -> list[str]:
    module = RUNS[run]
    result = module.analyze(run)
    # Round-trip through JSON so tuples, keys and NaN look exactly as stored.
    fresh = json.loads(json.dumps(result, indent=1))
    stored = json.loads((RESULTS / f'{run}.json').read_text())
    problems: list[str] = []
    worst = [0.0]
    compare(stored, fresh, run, problems, worst)
    if (RESULTS / f'{run}.md').read_text() != module.report(result):
        problems.append(f'{run}.md: rounded report differs')
    print(f'{run}: {"FAIL" if problems else "ok"} (largest float difference {worst[0]:.1e})')
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='*', metavar='run', help=f'any of {", ".join(RUNS)} (default: all)')
    args = parser.parse_args()
    unknown = set(args.runs) - RUNS.keys()
    if unknown:
        parser.error(f'unknown run: {", ".join(sorted(unknown))}')
    problems = [p for run in (args.runs or RUNS) for p in check(run)]
    for line in problems[:50]:
        print('  ' + line)
    if len(problems) > 50:
        print(f'  ... and {len(problems) - 50} more')
    raise SystemExit(1 if problems else 0)


if __name__ == '__main__':
    main()
