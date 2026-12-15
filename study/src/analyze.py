"""Item-level analysis of one run directory under study/data.

    python3 study/src/analyze.py pilot1            # write study/results/pilot1.{json,md}
    python3 study/src/analyze.py confirm --check   # recompute and compare with the stored JSON

Items are the unit of inference. The raw record files are verified against the
SHA-256 values in the run manifest before anything is computed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from runtime import sha256_file

STUDY = Path(__file__).resolve().parents[1]
QUD_PAIRS = (('S1', 'D1'), ('S2', 'D2'))
DELTA = 0.4          # equivalence bound in nats
BOOTSTRAP = 10_000
SEED = 20261115


def load(run: str) -> tuple[dict, dict]:
    """Return {(model, format): {item: {(context, target): log-odds}}} and missingness counts."""
    run_dir = STUDY / 'data' / run
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    cells, missing = {}, {}
    for info in manifest['runs']:
        path = run_dir / info['records']
        if sha256_file(path) != info['records_sha256']:
            raise SystemExit(f'{path} does not match its manifest hash')
        key = f"{info['model']}/{info['format']}"
        cells[key], missing[key] = {}, {'planned': 0, 'scored': 0}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            missing[key]['planned'] += 1
            if record['status'] == 'ok':
                missing[key]['scored'] += 1
                cells[key].setdefault(record['item_id'], {})[(record['context'], record['target'])] = record['log_odds_sg']
        if missing[key]['planned'] != info['planned']:
            raise SystemExit(f'{path} has {missing[key]["planned"]} records, manifest plans {info["planned"]}')
    return cells, missing


def item_quantities(lo: dict) -> dict:
    """Derived quantities of one item; None where a cell is missing."""
    def contrast(pairs, target='amb'):
        values = [lo[(a, target)] - lo[(b, target)] for a, b in pairs if (a, target) in lo and (b, target) in lo]
        return float(np.mean(values)) if len(values) == len(pairs) else None

    def get(context, target):
        return lo.get((context, target))

    q = {'lo_neutral': get('N', 'amb'), 'lo_same': get('N', 'same'), 'lo_diff': get('N', 'diff')}
    complete = None not in q.values()
    q['gap'] = q['lo_same'] - q['lo_diff'] if complete else None
    q['included'] = bool(complete and q['lo_same'] > q['lo_neutral'] > q['lo_diff'])
    q['neutral_index'] = (q['lo_neutral'] - q['lo_diff']) / q['gap'] if complete and q['gap'] else None
    q['d_qud'] = contrast(QUD_PAIRS)
    q['d_qud_w1'] = contrast(QUD_PAIRS[:1])
    q['d_qud_w2'] = contrast(QUD_PAIRS[1:])
    q['d_prior'] = contrast((('pS1', 'pD1'), ('pS2', 'pD2')))
    q['d_specific'] = q['d_qud'] - q['d_prior'] if None not in (q['d_qud'], q['d_prior']) else None
    q['d_explicit'] = contrast((('ES', 'ED'),))
    q['d_same'] = contrast(QUD_PAIRS, 'same')
    q['d_diff'] = contrast(QUD_PAIRS, 'diff')
    q['d_qud_scaled'] = q['d_qud'] / q['gap'] if q['d_qud'] is not None and q['gap'] else None
    # In each question context, is LO(same) > LO(diff)? An ordering only: either sentence may still
    # have the unexpected sign (report.control_signs counts those cases).
    q['anchors_hold'] = all((c, 'same') in lo and (c, 'diff') in lo and lo[(c, 'same')] > lo[(c, 'diff')]
                            for pair in QUD_PAIRS for c in pair)
    q['s_minus_n'] = contrast((('S1', 'N'), ('S2', 'N')))
    q['d_minus_n'] = contrast((('D1', 'N'), ('D2', 'N')))
    return q


def summarize(values: list[float]) -> dict:
    """Mean with t and bootstrap intervals over items."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    n = len(x)
    if n < 2:
        return {'n': n}
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    rng = np.random.default_rng(SEED)
    boot = x[rng.integers(0, n, size=(BOOTSTRAP, n))].mean(axis=1)
    nonzero = x[x != 0]
    return {
        'n': n, 'mean': mean, 'sd': sd, 'median': float(np.median(x)),
        'ci95': [mean - t95 * se, mean + t95 * se], 'ci90': [mean - t90 * se, mean + t90 * se],
        'boot95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        'positive': int((x > 0).sum()), 'dz': mean / sd if sd else None,
        'p_t': float(stats.ttest_1samp(x, 0).pvalue),
        'p_wilcoxon': float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0,
    }


def classify(summary: dict, p_adjusted: float, explicit: dict) -> str:
    """Evidence category of one model and format."""
    if p_adjusted < 0.05:
        return 'positive' if summary['mean'] > 0 else 'unpredicted direction'
    if -DELTA < summary['ci90'][0] and summary['ci90'][1] < DELTA and explicit.get('ci95', [0])[0] > 0:
        return 'meaningful null'
    return 'inconclusive'


def holm(pvalues: dict) -> dict:
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


MEASURES = ('gap', 'neutral_index', 'd_qud', 'd_qud_w1', 'd_qud_w2', 'd_prior', 'd_specific', 'd_explicit',
            'd_same', 'd_diff', 'd_qud_scaled', 's_minus_n', 'd_minus_n')


def analyze(run: str) -> dict:
    cells, missing = load(run)
    result = {'run': run, 'delta': DELTA, 'configurations': {}}
    for key, items in cells.items():
        per_item = {item: item_quantities(lo) for item, lo in sorted(items.items())}
        included = {item: q for item, q in per_item.items() if q['included']}
        entry = {'missing': missing[key], 'items': per_item, 'n_items': len(per_item), 'n_included': len(included),
                 'anchors_hold': sum(q['anchors_hold'] for q in per_item.values()),
                 'gap_at_least_2': sum(q['gap'] is not None and q['gap'] >= 2 for q in per_item.values()),
                 'all': {m: summarize([q[m] for q in per_item.values()]) for m in MEASURES},
                 'included': {m: summarize([q[m] for q in included.values()]) for m in MEASURES}}
        result['configurations'][key] = entry
    # Holm adjustment of the primary test across models, within each format.
    for fmt in sorted({key.split('/')[1] for key in cells}):
        keys = [key for key in cells if key.endswith('/' + fmt)]
        pvalues = {key: result['configurations'][key]['all']['d_qud'].get('p_t', 1.0) for key in keys}
        for key, value in holm(pvalues).items():
            entry = result['configurations'][key]
            entry['p_holm'] = value
            if 'mean' in entry['all']['d_qud']:
                entry['evidence'] = classify(entry['all']['d_qud'], value, entry['all']['d_explicit'])
    return result


def fmt_summary(s: dict) -> str:
    if 'mean' not in s:
        return 'n/a'
    return f"{s['mean']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] ({s['positive']}/{s['n']})"


def report(result: dict) -> str:
    lines = [f"# Analysis of run `{result['run']}`", '',
             'Cells: item mean in nats, 95% t interval over items, (items with a positive value / items).', '']
    header = ('configuration', 'scored', 'gap≥2', 'included', 'LO(same)>LO(diff)', 'Δ_QUD', 'Δ_QUD w1', 'Δ_QUD w2',
              'Δ_prior', 'Δ_QUD−Δ_prior', 'Δ_explicit', 'Δ_same', 'Δ_diff', 'p Holm', 'evidence')
    lines += ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for key, e in result['configurations'].items():
        a = e['all']
        lines.append('| ' + ' | '.join([
            key, f"{e['missing']['scored']}/{e['missing']['planned']}", f"{e['gap_at_least_2']}/{e['n_items']}",
            f"{e['n_included']}/{e['n_items']}", f"{e['anchors_hold']}/{e['n_items']}",
            *(fmt_summary(a[m]) for m in ('d_qud', 'd_qud_w1', 'd_qud_w2', 'd_prior', 'd_specific', 'd_explicit',
                                          'd_same', 'd_diff')),
            f"{e.get('p_holm', float('nan')):.4f}", e.get('evidence', 'n/a')]) + ' |')
    lines += ['', '## Neutral context and scale', '',
              '| configuration | anchor gap G | neutral index | Δ_QUD / G | Δ_QUD included items | S − N | D − N |',
              '|---|---|---|---|---|---|---|']
    for key, e in result['configurations'].items():
        a = e['all']
        lines.append(f"| {key} | {fmt_summary(a['gap'])} | {fmt_summary(a['neutral_index'])} | "
                     f"{fmt_summary(a['d_qud_scaled'])} | {fmt_summary(e['included']['d_qud'])} | "
                     f"{fmt_summary(a['s_minus_n'])} | {fmt_summary(a['d_minus_n'])} |")
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--check', action='store_true', help='compare with the stored result instead of writing')
    args = parser.parse_args()
    result = analyze(args.run)
    out = STUDY / 'results'
    out.mkdir(exist_ok=True)
    text = json.dumps(result, indent=1) + '\n'
    if args.check:
        stored = (out / f'{args.run}.json').read_text()
        raise SystemExit(0 if stored == text else f'stored {args.run}.json differs from recomputation')
    (out / f'{args.run}.json').write_text(text)
    (out / f'{args.run}.md').write_text(report(result))
    print(report(result))


if __name__ == '__main__':
    main()
