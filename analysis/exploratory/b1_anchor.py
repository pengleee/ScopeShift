"""B1: anchor-normalised position of the ambiguous sentence between the two control replies.

    python analysis/exploratory/b1_anchor.py

Exploratory and post hoc (B1). Writes
analysis/exploratory/out/b1_*.csv and b1.json.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import stats

from common import (INTERPRETATION, MODELS, NOT_ADMITTED, OUT, SEED, STABLE_GAP, anchor_index, load_run, logp,
                    summarize, write_csv)

CONTEXTS = ('N', 'D1', 'D2', 'S1', 'S2')
PAIRS = (('S1', 'D1'), ('S2', 'D2'))
STATUS_PAIRS = {'live': ('LsS1', 'LsD1'), 'replaced': ('RsS1', 'RsD1')}
STRINGS = ('sg', 'pl')
TRUNCATE = (-1.0, 2.0)


def cell(cells: dict, context: str, string: str) -> dict | None:
    """pi for one item, context and string, with its anchor gap; None if a reply is missing."""
    try:
        a = logp(cells[(context, 'amb')], string)
        m = logp(cells[(context, 'same')], string)
        d = logp(cells[(context, 'diff')], string)
    except KeyError:
        return None
    gap = m - d
    value = anchor_index(a, m, d) if gap != 0 else math.nan
    return {'logp_amb': a, 'logp_same': m, 'logp_diff': d, 'gap': gap, 'pi': value,
            'stable': abs(gap) >= STABLE_GAP}


def pi_value(c: dict | None, sensitivity: bool) -> float | None:
    """pi used in an analysis: unstable cells missing (main) or kept and truncated (sensitivity)."""
    if c is None or math.isnan(c['pi']):
        return None
    if sensitivity:
        return float(min(max(c['pi'], TRUNCATE[0]), TRUNCATE[1]))
    return c['pi'] if c['stable'] else None


def contrast(cells_by_context: dict, pairs, string: str, sensitivity: bool) -> float | None:
    """Mean over wordings of pi(S_w) - pi(D_w), using wordings where both cells are usable."""
    diffs = []
    for s_ctx, d_ctx in pairs:
        s = pi_value(cells_by_context.get((s_ctx, string)), sensitivity)
        d = pi_value(cells_by_context.get((d_ctx, string)), sensitivity)
        if s is not None and d is not None:
            diffs.append(s - d)
    return float(np.mean(diffs)) if diffs else None


def average(values) -> float | None:
    kept = [v for v in values if v is not None]
    return float(np.mean(kept)) if kept else None


def shifts(exp1: dict) -> list[dict]:
    """Post hoc, descriptive, added after the B1 results were seen (not in the exploratory plan).

    For each reply x and string s, the item mean of 1/2 sum_w [log P_x(s | S_w) - log P_x(s | D_w)].
    It shows which log-probabilities move when the shared-object question replaces the distributive
    one. Rows 'mean' (average of the two strings: the part common to both) and 'sg_minus_pl' are
    added; for the ambiguous reply 'sg_minus_pl' is Delta_Q exactly, for the control replies it is
    Delta_same and Delta_different of the paper.
    """
    rows = []
    for (model, fmt), items in sorted(exp1.items(), key=lambda kv: (kv[0][1] != 'raw', MODELS.index(kv[0][0]))):
        for target in ('amb', 'same', 'diff'):
            per_string = {string: [float(np.mean([logp(cells[(s_ctx, target)], string)
                                                  - logp(cells[(d_ctx, target)], string) for s_ctx, d_ctx in PAIRS]))
                                   for _, cells in sorted(items.items())] for string in STRINGS}
            per_string['mean'] = [(a + b) / 2 for a, b in zip(per_string['sg'], per_string['pl'])]
            per_string['sg_minus_pl'] = [a - b for a, b in zip(per_string['sg'], per_string['pl'])]
            for string, values in per_string.items():
                rows.append({'model': model, 'format': fmt, 'admitted': (model, fmt) not in NOT_ADMITTED,
                             'reply': target, 'string': string, **summarize(values, SEED)})
    return rows


def main() -> None:
    exp1 = load_run('confirm')
    cell_rows, item_rows, summary_rows, consistency_rows, outside_rows = [], [], [], [], []
    for (model, fmt), items in sorted(exp1.items(), key=lambda kv: (kv[0][1] != 'raw', MODELS.index(kv[0][0]))):
        admitted = (model, fmt) not in NOT_ADMITTED
        per_item = {}
        for item, cells in sorted(items.items()):
            by_ctx = {}
            for context in CONTEXTS:
                for string in STRINGS:
                    c = cell(cells, context, string)
                    by_ctx[(context, string)] = c
                    if c is not None:
                        cell_rows.append({'model': model, 'format': fmt, 'item': item, 'context': context,
                                          'string': string, **c})
            per_item[item] = by_ctx
        for analysis in ('main', 'sensitivity'):
            sens = analysis == 'sensitivity'
            values = {'dpi_sg': [], 'dpi_pl': [], 'dpi': []}
            for item, by_ctx in per_item.items():
                sg = contrast(by_ctx, PAIRS, 'sg', sens)
                pl = contrast(by_ctx, PAIRS, 'pl', sens)
                both = average([sg, pl])
                values['dpi_sg'].append(sg)
                values['dpi_pl'].append(pl)
                values['dpi'].append(both)
                item_rows.append({'model': model, 'format': fmt, 'analysis': analysis, 'item': item,
                                  'dpi_sg': sg, 'dpi_pl': pl, 'dpi': both})
            for measure, vals in values.items():
                summary_rows.append({'experiment': 1, 'model': model, 'format': fmt, 'admitted': admitted,
                                     'analysis': analysis, 'measure': measure, **summarize(vals, SEED)})
        # consistency: Spearman of pi_sg and pi_pl over (item, context) cells stable for both strings
        pairs = [(by_ctx[(c, 'sg')]['pi'], by_ctx[(c, 'pl')]['pi']) for by_ctx in per_item.values() for c in CONTEXTS
                 if by_ctx[(c, 'sg')] and by_ctx[(c, 'pl')] and by_ctx[(c, 'sg')]['stable'] and by_ctx[(c, 'pl')]['stable']]
        rho, p = stats.spearmanr([a for a, _ in pairs], [b for _, b in pairs])
        consistency_rows.append({'model': model, 'format': fmt, 'admitted': admitted, 'cells': len(pairs),
                                 'spearman_rho': float(rho), 'p': float(p)})
        for string in STRINGS:
            cs = [by_ctx[(c, string)] for by_ctx in per_item.values() for c in CONTEXTS if by_ctx[(c, string)]]
            stable = [c for c in cs if c['stable']]
            outside_rows.append({'model': model, 'format': fmt, 'string': string, 'cells': len(cs),
                                 'stable': len(stable), 'unstable': len(cs) - len(stable),
                                 'stable_below_0': sum(c['pi'] < 0 for c in stable),
                                 'stable_above_1': sum(c['pi'] > 1 for c in stable)})

    # Secondary: Experiment 2, short lag, first wording, live and replaced question.
    exp2 = load_run('status_confirm')
    exp2_items, exp2_summary = [], []
    for model in MODELS:
        items = exp2[(model, 'raw')]
        for analysis in ('main', 'sensitivity'):
            sens = analysis == 'sensitivity'
            values = {}
            for item, cells in sorted(items.items()):
                row = {'model': model, 'analysis': analysis, 'item': item}
                for status, (s_ctx, d_ctx) in STATUS_PAIRS.items():
                    by_ctx = {(ctx, string): cell(cells, ctx, string) for ctx in (s_ctx, d_ctx) for string in STRINGS}
                    for string in STRINGS:
                        row[f'dpi_{status}_{string}'] = contrast(by_ctx, ((s_ctx, d_ctx),), string, sens)
                    row[f'dpi_{status}'] = average([row[f'dpi_{status}_sg'], row[f'dpi_{status}_pl']])
                for suffix in ('_sg', '_pl', ''):
                    live, repl = row[f'dpi_live{suffix}'], row[f'dpi_replaced{suffix}']
                    row[f'dpi_status{suffix}'] = live - repl if live is not None and repl is not None else None
                exp2_items.append(row)
                for key, value in row.items():
                    if key.startswith('dpi_'):
                        values.setdefault(key, []).append(value)
            for measure, vals in values.items():
                exp2_summary.append({'experiment': 2, 'model': model, 'format': 'raw', 'admitted': True,
                                     'analysis': analysis, 'measure': measure, **summarize(vals, SEED)})

    shift_rows = shifts(exp1)
    write_csv('b1_cells.csv', cell_rows)
    write_csv('b1_items.csv', item_rows)
    write_csv('b1_summary.csv', summary_rows + exp2_summary)
    write_csv('b1_consistency.csv', consistency_rows)
    write_csv('b1_outside.csv', outside_rows)
    write_csv('b1_exp2_items.csv', exp2_items)
    write_csv('b1_shifts.csv', shift_rows)
    (OUT / 'b1.json').write_text(json.dumps({
        'analysis': 'B1 anchor normalisation (exploratory, post hoc)',
        'interpretation': INTERPRETATION,
        'stable_gap_nats': 1.0, 'truncation_sensitivity': list(TRUNCATE), 'seed': SEED,
        'summary': summary_rows + exp2_summary, 'consistency': consistency_rows, 'outside_0_1': outside_rows,
        'shifts_note': 'post hoc, descriptive, added after the B1 results were seen; not in the exploratory plan',
        'shifts': shift_rows,
    }, ensure_ascii=False, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    print('B1 done:', len(cell_rows), 'cells')


if __name__ == '__main__':
    main()
