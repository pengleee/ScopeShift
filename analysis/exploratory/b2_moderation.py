"""B2: does the item-level contrast depend on where the ambiguous reply sits between the anchors?

    python analysis/exploratory/b2_moderation.py

Exploratory and post hoc (B2). The reading-selection account
predicts an inverted U: Delta_Q(i) largest for items whose neutral-context position pi_N lies
between the anchors, so beta2 < 0 with the vertex inside (0, 1). Writes
analysis/exploratory/out/b2_*.csv, b2.json and b2_moderation.{pdf,png}.
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use('pdf')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from b1_anchor import PAIRS, STRINGS, cell, pi_value  # noqa: E402
from common import (BOOTSTRAP, MODEL_NAMES, MODELS, NOT_ADMITTED, OUT, SEED, load_run, logp, lowess,  # noqa: E402
                    ols_hc3, write_csv)

TABLE_2 = {'llama3': 0.96, 'qwen2.5': 0.39, 'gemma3': 0.47}   # plain-text Delta_Q means in the paper
SHOWN = (-1.2, 2.2)                                            # x range of the figure


def delta_q(cells: dict) -> float:
    """Delta_Q(i) = 1/2 sum_w [LO(S_w) - LO(D_w)] for the ambiguous reply, as in the frozen analysis."""
    values = []
    for s_ctx, d_ctx in PAIRS:
        lo = {}
        for ctx in (s_ctx, d_ctx):
            record = cells[(ctx, 'amb')]
            lo[ctx] = float(record['log_odds_sg'])
            if abs(lo[ctx] - (logp(record, 'sg') - logp(record, 'pl'))) > 1e-9:
                raise SystemExit(f'{record["trial_id"]}: log_odds_sg is not sg minus pl')
        values.append(lo[s_ctx] - lo[d_ctx])
    return float(np.mean(values))


def neutral_position(cells: dict, sensitivity: bool) -> float | None:
    """pi_N(i): mean over strings of the usable neutral-context pi values (B1 rules)."""
    values = [pi_value(cell(cells, 'N', string), sensitivity) for string in STRINGS]
    kept = [v for v in values if v is not None]
    return float(np.mean(kept)) if kept else None


def fit(pi_n: np.ndarray, dq: np.ndarray, seed: int) -> dict:
    """Quadratic fit of Delta_Q on centred pi_N with HC3 and pairs-bootstrap intervals."""
    n = len(dq)
    centre = float(pi_n.mean())
    x = pi_n - centre
    X = np.column_stack([np.ones(n), x, x ** 2])
    beta, se = ols_hc3(X, dq)
    tq = float(stats.t.ppf(0.975, n - 3))
    resid = dq - X @ beta
    r2 = 1 - float(resid @ resid) / float(((dq - dq.mean()) ** 2).sum())
    leverage = np.einsum('ij,jk,ik->i', X, np.linalg.inv(X.T @ X), X)   # diagnostic: hat values
    vertex = centre - beta[1] / (2 * beta[2]) if beta[2] != 0 else math.nan
    rng = np.random.default_rng(seed)
    b2s, vertices = np.empty(BOOTSTRAP), np.empty(BOOTSTRAP)
    for k, rows in enumerate(rng.integers(0, n, size=(BOOTSTRAP, n))):
        coef = np.linalg.lstsq(X[rows], dq[rows], rcond=None)[0]
        b2s[k] = coef[2]
        vertices[k] = centre - coef[1] / (2 * coef[2]) if coef[2] != 0 else math.nan
    finite = vertices[np.isfinite(vertices)]
    lo, hi = beta[2] - tq * se[2], beta[2] + tq * se[2]
    if hi < 0 and 0 < vertex < 1:
        verdict = 'consistent'
    elif lo > 0:
        verdict = 'opposite'
    else:
        verdict = 'uncertain'
    return {'n': n, 'pi_n_mean': centre, 'dq_mean': float(dq.mean()), 'r2': r2, 'max_leverage': float(leverage.max()),
            'beta0': float(beta[0]), 'beta1': float(beta[1]), 'beta2': float(beta[2]),
            'se0_hc3': float(se[0]), 'se1_hc3': float(se[1]), 'se2_hc3': float(se[2]),
            'beta2_hc3_lo': float(lo), 'beta2_hc3_hi': float(hi),
            'beta2_boot_lo': float(np.percentile(b2s, 2.5)), 'beta2_boot_hi': float(np.percentile(b2s, 97.5)),
            'vertex': float(vertex),
            'vertex_boot_lo': float(np.percentile(finite, 2.5)) if len(finite) else math.nan,
            'vertex_boot_hi': float(np.percentile(finite, 97.5)) if len(finite) else math.nan,
            'boot_no_vertex_share': float(1 - len(finite) / BOOTSTRAP),
            'verdict': verdict}


def main() -> None:
    exp1 = load_run('confirm')

    # The re-computed item-level Delta_Q must reproduce the paper before anything else is done.
    check_rows = []
    for model in MODELS:
        mean = float(np.mean([delta_q(cells) for cells in exp1[(model, 'raw')].values()]))
        check_rows.append({'model': model, 'dq_mean': mean, 'rounded': round(mean, 2), 'table_2': TABLE_2[model],
                           'match': round(mean, 2) == TABLE_2[model]})
    write_csv('b2_dq_check.csv', check_rows)
    if not all(row['match'] for row in check_rows):
        raise SystemExit('Delta_Q means do not reproduce Table 2; B2 stops here')

    item_rows, fit_rows, curve_rows = [], [], []
    panels = {}
    for fmt in ('raw', 'chat'):
        for model in MODELS:
            items = exp1[(model, fmt)]
            for analysis in ('main', 'sensitivity'):
                sens = analysis == 'sensitivity'
                kept, excluded = [], 0
                for item, cells in sorted(items.items()):
                    position = neutral_position(cells, sens)
                    dq = delta_q(cells)
                    item_rows.append({'model': model, 'format': fmt, 'analysis': analysis, 'item': item,
                                      'pi_n': position, 'dq': dq})
                    if position is None:
                        excluded += 1
                    else:
                        kept.append((position, dq))
                pi_n = np.array([p for p, _ in kept])
                dq = np.array([d for _, d in kept])
                result = fit(pi_n, dq, SEED)
                outside = int(((pi_n < SHOWN[0]) | (pi_n > SHOWN[1])).sum())
                fit_rows.append({'model': model, 'format': fmt, 'admitted': (model, fmt) not in NOT_ADMITTED,
                                 'analysis': analysis, 'excluded': excluded, 'outside_shown_range': outside,
                                 **result})
                if fmt == 'raw':
                    xs, ys = lowess(pi_n, dq)
                    for x_value, y_value in zip(xs, ys):
                        curve_rows.append({'model': model, 'analysis': analysis, 'pi_n': float(x_value),
                                           'lowess': float(y_value)})
                    panels[(model, analysis)] = (pi_n, dq, xs, ys, result, outside)

    write_csv('b2_items.csv', item_rows)
    write_csv('b2_fits.csv', fit_rows)
    write_csv('b2_lowess.csv', curve_rows)
    plot(panels)
    (OUT / 'b2.json').write_text(json.dumps({
        'analysis': 'B2 item-level moderation by the neutral-context anchor position (exploratory, post hoc)',
        'prediction': 'reading selection: beta2 < 0 and the vertex inside (0, 1)',
        'verdict_rule': 'consistent if the HC3 95% interval of beta2 is below 0 and the vertex estimate is in (0, 1); '
                        'opposite if that interval is above 0; otherwise uncertain',
        'sensitivity_note': 'post hoc, added after the pi_N distribution was seen: the B1 sensitivity rule '
                            '(all cells kept, pi truncated to [-1, 2]) applied to pi_N; not in the exploratory plan',
        'dq_check': check_rows, 'fits': fit_rows,
    }, ensure_ascii=False, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    print('B2 done:', ', '.join(f"{r['model']} {r['format']} {r['analysis']}: {r['verdict']}" for r in fit_rows))


def plot(panels: dict) -> None:
    matplotlib.rcdefaults()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True)
    grid = np.linspace(*SHOWN, 200)
    for col, model in enumerate(MODELS):
        for row, analysis in enumerate(('main', 'sensitivity')):
            ax = axes[row][col]
            pi_n, dq, xs, ys, result, outside = panels[(model, analysis)]
            shown = (pi_n >= SHOWN[0]) & (pi_n <= SHOWN[1])
            ax.scatter(pi_n[shown], dq[shown], s=6, color='0.45', linewidths=0)
            inside = (xs >= SHOWN[0]) & (xs <= SHOWN[1])
            ax.plot(xs[inside], ys[inside], color='#1f5fa8', lw=1.2, label='LOWESS')
            g = grid - result['pi_n_mean']
            ax.plot(grid, result['beta0'] + result['beta1'] * g + result['beta2'] * g ** 2, color='#c0392b',
                    lw=1.0, ls='--', label='quadratic fit')
            ax.axvspan(0, 1, color='0.93', zorder=0)
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_xlim(*SHOWN)
            title = MODEL_NAMES[model] + (', planned rule' if analysis == 'main' else ', truncated (post hoc)')
            ax.set_title(title, fontsize=8)
            note = f"n = {result['n']}" + (f', {outside} outside the range shown' if outside else '')
            ax.text(0.03, 0.95, note, transform=ax.transAxes, va='top', fontsize=6)
            if col == 0:
                ax.set_ylabel(r'$\Delta_Q$ per item (nats)')
    fig.supxlabel(r'neutral-context position $\pi_N$ (0 = like a different N, 1 = like the same N)', fontsize=7,
                  y=0.06)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', ncol=2, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / 'b2_moderation.pdf', metadata={'CreationDate': None})
    fig.savefig(OUT / 'b2_moderation.png', dpi=200, metadata={'Software': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
