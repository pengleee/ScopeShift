"""Shared helpers for the exploratory re-analyses.

Records are read only, after their SHA-256 has been checked against the run
manifest. Nothing here writes under study/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'study'
OUT = Path(__file__).resolve().parent / 'out'
MODELS = ('llama3', 'qwen2.5', 'gemma3')
MODEL_NAMES = {'llama3': 'Llama 3 8B', 'qwen2.5': 'Qwen2.5 7B', 'gemma3': 'Gemma 3 12B'}
SEED = 20261205
BOOTSTRAP = 10_000
STABLE_GAP = 1.0      # nats: |log P_same(s) - log P_diff(s)| below this is an unstable cell
NOT_ADMITTED = {('gemma3', 'chat')}
INTERPRETATION = ('Delta_pi > 0 means that the ambiguous sentence moves towards the "the same" anchor, beyond the '
                  'effect the question has on all three replies. This is compatible with reading selection but does '
                  'not prove it.')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_run(run: str) -> dict:
    """{(model, format): {item: {(context, target): record}}} for one run, hashes verified."""
    run_dir = STUDY / 'data' / run
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    out = {}
    for info in manifest['runs']:
        path = run_dir / info['records']
        if sha256_file(path) != info['records_sha256']:
            raise SystemExit(f'{path} does not match its manifest hash')
        cells = {}
        n = 0
        for line in path.read_text().splitlines():
            record = json.loads(line)
            n += 1
            if record['status'] != 'ok':
                continue
            cells.setdefault(record['item_id'], {})[(record['context'], record['target'])] = record
        if n != info['planned']:
            raise SystemExit(f'{path}: {n} records, manifest plans {info["planned"]}')
        out[(info['model'], info['format'])] = cells
    return out


def logp(record: dict, string: str) -> float:
    """log P_x(s): sum of the log-probabilities of the scored tokens of string s ('sg' or 'pl')."""
    return float(record['scores'][string]['logprob'])


def anchor_index(a: float, m: float, d: float) -> float:
    """pi = (P_amb - P_diff) / (P_same - P_diff) from log-probabilities, computed stably.

    Dividing numerator and denominator by P_diff gives expm1(a - d) / expm1(m - d).
    """
    return math.expm1(a - d) / math.expm1(m - d)


def summarize(values, seed: int = SEED) -> dict:
    """Item mean, 95% and 90% t intervals, percentile bootstrap 95% interval, median."""
    x = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    n = len(x)
    if n < 2:
        return {'n': n}
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(BOOTSTRAP, n))].mean(axis=1)
    return {'n': n, 'mean': mean, 'sd': sd, 'median': float(np.median(x)),
            'ci95_lo': mean - t95 * se, 'ci95_hi': mean + t95 * se,
            'ci90_lo': mean - t90 * se, 'ci90_hi': mean + t90 * se,
            'boot95_lo': float(np.percentile(boot, 2.5)), 'boot95_hi': float(np.percentile(boot, 97.5)),
            'p_t': float(stats.ttest_1samp(x, 0).pvalue)}


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares coefficients and HC3 standard errors (MacKinnon and White 1985)."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum('ij,jk,ik->i', X, XtX_inv, X)
    omega = (resid / (1 - h)) ** 2
    cov = XtX_inv @ (X.T * omega) @ X @ XtX_inv
    return beta, np.sqrt(np.diag(cov))


def lowess(x: np.ndarray, y: np.ndarray, frac: float = 2 / 3, iterations: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Locally linear LOWESS with tricube weights and bisquare robustness steps (Cleveland 1979).

    frac is the share of points in each neighbourhood; iterations is the number of robustness
    steps after the first fit (R's lowess defaults: f = 2/3, iter = 3). Returns the sorted x
    values and the fitted values there.
    """
    order = np.argsort(x)
    x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]
    n = len(x)
    r = max(2, min(n, int(frac * n + 1e-7)))   # neighbourhood size as in R's lowess (clowess)
    robust = np.ones(n)
    fitted = np.zeros(n)
    for _ in range(iterations + 1):
        for i in range(n):
            dist = np.abs(x - x[i])
            h = np.sort(dist)[r - 1]
            w = np.clip(1 - (dist / h) ** 3, 0, None) ** 3 if h > 0 else (dist == 0).astype(float)
            w = w * robust
            A = np.vstack([np.ones(n), x - x[i]]).T
            W = A.T * w
            coef = np.linalg.lstsq(W @ A, W @ y, rcond=None)[0]
            fitted[i] = coef[0]
        resid = y - fitted
        s = np.median(np.abs(resid))
        if s == 0:
            break
        u = resid / (6 * s)
        robust = np.clip(1 - u ** 2, 0, None) ** 2
    return x, fitted


def circular_block_bootstrap(series: np.ndarray, block: int, reps: int, seed: int) -> np.ndarray:
    """Means of circular moving-block resamples of a series ordered along a ring."""
    x = np.asarray(series, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(reps, -1)[:, :n]
    return x[idx].mean(axis=1)


def node_sharing_interval(values: np.ndarray, nodes: list[set], level: float) -> tuple[float, float, float]:
    """Mean and normal-approximation interval when observations sharing a node may be correlated.

    Variance of the mean = sum over pairs (i, k) that share a node (including i = k) of e_i e_k / n^2.
    """
    x = np.asarray(values, float)
    n = len(x)
    e = x - x.mean()
    var = 0.0
    for i in range(n):
        for k in range(n):
            if i == k or nodes[i] & nodes[k]:
                var += e[i] * e[k]
    se = math.sqrt(max(var, 0.0)) / n
    z = stats.norm.ppf(0.5 + level / 2)
    return float(x.mean()), float(x.mean() - z * se), float(x.mean() + z * se)


def write_csv(name: str, rows: list[dict]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fields = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})
    return path


def fmt(value):
    """Floats with 6 decimals in the csv files."""
    if isinstance(value, float):
        if math.isnan(value):
            return ''
        return f'{value:.6f}'
    return value
