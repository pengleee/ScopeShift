"""B4: the prior configuration reuses another item's question; do intervals that ignore this change?

    python analysis/exploratory/b4_dependence.py

Exploratory and post hoc (B4), plain-text format of Experiment 1.
Determines from the prompts which item's question each prior dialogue borrows, tests for
dependence along the borrowing chain, and recomputes the intervals of Delta_prior and
Delta_Q - Delta_prior with a circular block bootstrap and a node-sharing variance. Writes
analysis/exploratory/out/b4_*.csv and b4.json.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import stats

from common import (BOOTSTRAP, MODELS, OUT, SEED, circular_block_bootstrap, load_run, node_sharing_interval,
                    summarize, write_csv)

LIVE = {'pS1': 'S1', 'pD1': 'D1', 'pS2': 'S2', 'pD2': 'D2'}   # prior context -> live context of the same question
QUD_PAIRS = (('S1', 'D1'), ('S2', 'D2'))
PRIOR_PAIRS = (('pS1', 'pD1'), ('pS2', 'pD2'))
BLOCKS = (2, 5)
BOUND = 0.4          # the frozen equivalence bound of Experiment 1, in nats
PERMUTATIONS = 10_000
# tab:controls of the paper (table_controls_raw.tex), plain text: mean, 95% interval, two decimals.
TABLE_CONTROLS = {'llama3': {'d_prior': (0.41, 0.29, 0.53), 'd_specific': (0.55, 0.36, 0.73)},
                  'qwen2.5': {'d_prior': (0.39, 0.27, 0.51), 'd_specific': (0.00, -0.18, 0.18)},
                  'gemma3': {'d_prior': (0.65, 0.52, 0.79), 'd_specific': (-0.19, -0.39, 0.02)}}
QUANTITIES = {'d_prior': 'Δprior', 'd_specific': 'ΔQ − Δprior'}


def first_question(prefix: str) -> str:
    first = prefix.split('\n', 1)[0]
    if not first.startswith('Dana: '):
        raise SystemExit(f'unexpected prompt: {first!r}')
    return first[len('Dana: '):]


def borrowing(items: dict) -> tuple[dict, list[dict]]:
    """src(i): the item whose live question the prior dialogues of item i repeat, from the prompts."""
    live_questions = {}
    for item, cells in items.items():
        for context in LIVE.values():
            live_questions.setdefault((context, first_question(cells[(context, 'amb')]['prefix'])), []).append(item)
    src, rows = {}, []
    for item, cells in sorted(items.items(), key=lambda kv: int(kv[0][1:])):
        sources = {}
        for prior, live in LIVE.items():
            matches = live_questions.get((live, first_question(cells[(prior, 'amb')]['prefix'])), [])
            if len(matches) != 1:
                raise SystemExit(f'{item} {prior}: {len(matches)} items ask this question live')
            sources[prior] = matches[0]
        same = len(set(sources.values())) == 1
        rows.append({'item': item, **{f'src_{k}': v for k, v in sources.items()}, 'one_source': same,
                     'self': item in sources.values()})
        if same:
            src[item] = sources['pS1']
    return src, rows


def ring_order(src: dict) -> list[str] | None:
    """Items in the order i, src(i), src(src(i)), ... if the borrowing is one cycle through all items."""
    start = min(src, key=lambda item: int(item[1:]))
    order, item = [], start
    while True:
        order.append(item)
        item = src[item]
        if item == start or item in order:
            break
    return order if item == start and len(order) == len(src) else None


def lag1(x: np.ndarray) -> float:
    """Circular lag-1 autocorrelation along the ring."""
    e = x - x.mean()
    return float((e * np.roll(e, -1)).sum() / (e * e).sum())


def permutation_p(statistic, x: np.ndarray, y: np.ndarray | None, seed: int) -> tuple[float, float]:
    """Observed statistic and two-sided permutation p-value (positions of x shuffled)."""
    observed = statistic(x, y)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(PERMUTATIONS):
        if abs(statistic(rng.permutation(x), y)) >= abs(observed) - 1e-12:
            hits += 1
    return observed, (hits + 1) / (PERMUTATIONS + 1)


def category(lo95: float, hi95: float, lo90: float, hi90: float) -> str:
    """The paper's reading of an interval (Experiment 1), without the multiplicity adjustment."""
    if lo95 > 0:
        return 'positive'
    if hi95 < 0:
        return 'negative'
    if -BOUND < lo90 and hi90 < BOUND:
        return 'within'
    return 'uncertain'


def main() -> None:
    exp1 = load_run('confirm')
    src, borrow_rows = borrowing(exp1[('llama3', 'raw')])
    # The prompts are the same in every model; check that the structure is too.
    for model in MODELS[1:]:
        if borrowing(exp1[(model, 'raw')])[0] != src:
            raise SystemExit(f'{model}: different borrowing structure')
    order = ring_order(src) if len(src) == len(borrow_rows) else None
    structure = {'items': len(borrow_rows), 'one_source_per_item': all(r['one_source'] for r in borrow_rows),
                 'borrows_own_question': sum(r['self'] for r in borrow_rows), 'single_ring': order is not None,
                 'ring_start': order[:3] if order else None, 'ring_end': order[-2:] if order else None}
    if order is None:
        raise SystemExit('the borrowing does not form one ring; the planned block bootstrap does not apply')

    dependence_rows, interval_rows, tost_rows, check_rows = [], [], [], []
    for model in MODELS:
        items = exp1[(model, 'raw')]

        def contrast(item, pairs):
            cells = items[item]
            return float(np.mean([cells[(s, 'amb')]['log_odds_sg'] - cells[(d, 'amb')]['log_odds_sg'] for s, d in pairs]))

        dq = np.array([contrast(i, QUD_PAIRS) for i in order])
        prior = np.array([contrast(i, PRIOR_PAIRS) for i in order])
        values = {'d_prior': prior, 'd_specific': dq - prior}
        dq_src = np.array([contrast(src[i], QUD_PAIRS) for i in order])

        # The re-computed t intervals must reproduce the paper's table before anything else.
        for name, x in values.items():
            s = summarize(x, SEED)
            got = tuple(round(v, 2) + 0.0 for v in (s['mean'], s['ci95_lo'], s['ci95_hi']))
            check_rows.append({'model': model, 'quantity': name, 'mean': s['mean'], 'ci95_lo': s['ci95_lo'],
                               'ci95_hi': s['ci95_hi'], 'paper': ' '.join(f'{v:+.2f}' for v in TABLE_CONTROLS[model][name]),
                               'match': got == TABLE_CONTROLS[model][name]})
        if not all(row['match'] for row in check_rows if row['model'] == model):
            write_csv('b4_table_check.csv', check_rows)
            raise SystemExit(f'{model}: recomputed intervals do not reproduce the paper; B4 stops here')

        rho, p_rho = permutation_p(lambda a, b: float(stats.spearmanr(a, b)[0]), prior, dq_src, SEED)
        nodes = [{i, src[i]} for i in order]
        for name, x in values.items():
            r1, p_r1 = permutation_p(lambda a, _: lag1(a), x, None, SEED)
            dependence_rows.append({'model': model, 'quantity': name, 'lag1_autocorrelation': r1, 'p_lag1': p_r1,
                                    'spearman_dprior_dq_src': rho, 'p_spearman': p_rho,
                                    'dependent': bool(p_r1 < 0.05 or p_rho < 0.05)})
            s = summarize(x, SEED)
            intervals = {'t': (s['ci95_lo'], s['ci95_hi'], s['ci90_lo'], s['ci90_hi'])}
            for block in BLOCKS:
                means = circular_block_bootstrap(x, block, BOOTSTRAP, SEED)
                intervals[f'block{block}'] = tuple(float(np.percentile(means, q)) for q in (2.5, 97.5, 5, 95))
            _, lo95, hi95 = node_sharing_interval(x, nodes, 0.95)
            _, lo90, hi90 = node_sharing_interval(x, nodes, 0.90)
            intervals['nodes'] = (lo95, hi95, lo90, hi90)
            original = category(*intervals['t'])
            for method, (lo95, hi95, lo90, hi90) in intervals.items():
                cat = category(lo95, hi95, lo90, hi90)
                interval_rows.append({'model': model, 'quantity': name, 'method': method, 'mean': s['mean'],
                                      'ci95_lo': lo95, 'ci95_hi': hi95, 'ci90_lo': lo90, 'ci90_hi': hi90,
                                      'width95': hi95 - lo95, 'category': cat,
                                      'changed': cat != original})

        # Post hoc equivalence test of Delta_Q - Delta_prior with b = min(mean Delta_Q / 2, 0.4).
        x = values['d_specific']
        n, mean, se = len(x), float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))
        b = min(float(dq.mean()) / 2, BOUND)
        p_lower = float(stats.t.sf((mean + b) / se, n - 1))     # H0: mu <= -b
        p_upper = float(stats.t.cdf((mean - b) / se, n - 1))    # H0: mu >= b
        t90 = float(stats.t.ppf(0.95, n - 1))
        row = {'model': model, 'dq_mean': float(dq.mean()), 'bound': b, 'mean': mean,
               'ci90_lo': mean - t90 * se, 'ci90_hi': mean + t90 * se,
               'p_lower': p_lower, 'p_upper': p_upper, 'p_tost': max(p_lower, p_upper),
               'equivalent_t': bool(max(p_lower, p_upper) < 0.05)}
        for block in BLOCKS:
            match = [r for r in interval_rows if r['model'] == model and r['quantity'] == 'd_specific'
                     and r['method'] == f'block{block}'][0]
            row[f'block{block}_ci90_lo'], row[f'block{block}_ci90_hi'] = match['ci90_lo'], match['ci90_hi']
            row[f'block{block}_within'] = bool(-b < match['ci90_lo'] and match['ci90_hi'] < b)
        tost_rows.append(row)

    write_csv('b4_borrowing.csv', borrow_rows)
    write_csv('b4_table_check.csv', check_rows)
    write_csv('b4_dependence.csv', dependence_rows)
    write_csv('b4_intervals.csv', interval_rows)
    write_csv('b4_tost.csv', tost_rows)
    others = [r for r in interval_rows if r['method'] != 't']
    t_width = {(r['model'], r['quantity']): r['width95'] for r in interval_rows if r['method'] == 't'}
    ratios = [r['width95'] / t_width[(r['model'], r['quantity'])] for r in others]
    write_csv('b4_category_summary.csv', [{'compared_with': 't', 'cells': len(others),
                                           'changed': sum(r['changed'] for r in others),
                                           'min_width_ratio': min(ratios), 'max_width_ratio': max(ratios)}])
    (OUT / 'b4.json').write_text(json.dumps({
        'analysis': 'B4 dependence through the borrowed question in the prior configuration (exploratory, post hoc)',
        'structure': structure, 'ring_order': order,
        'category_rule': '95% interval above 0: positive; below 0: negative; otherwise 90% interval within ±0.4: '
                         'within; otherwise uncertain (the rule of Experiment 1 without the Holm adjustment)',
        'tost_note': 'post hoc; bound b = min(mean Delta_Q / 2, 0.4) with the unrounded mean',
        'mixed_model': 'not done: optional and descriptive in the plan; no mixed-model implementation in the pinned '
                       'environment',
        'table_check': check_rows, 'dependence': dependence_rows, 'intervals': interval_rows, 'tost': tost_rows,
    }, ensure_ascii=False, indent=1))
    print('B4 done:', structure)


if __name__ == '__main__':
    main()
