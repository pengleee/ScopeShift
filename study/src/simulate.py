"""Precision simulation for the confirmation sample size.

    python3 study/src/simulate.py pilot2

Uses the pilot's item-level standard deviation of the QUD effect. Because eight
items estimate a standard deviation poorly, the simulation also uses its upper
80% confidence bound. For each candidate number of items it reports the
expected half-width of the 95% interval, the power to detect an effect of
DELTA at the Holm worst-case level, and the probability of declaring
equivalence (90% interval inside +-DELTA) when the true effect is zero.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from analyze import DELTA, SEED, STUDY

SIMULATIONS = 20_000
CANDIDATES = (40, 60, 90, 120)
ALPHA_HOLM = 0.05 / 3   # smallest Holm threshold with three models


def simulate(sd: float, n: int, rng: np.random.Generator) -> dict:
    def draw(mean):
        x = rng.normal(mean, sd, size=(SIMULATIONS, n))
        return x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(n)

    mean, se = draw(DELTA)
    power = float((np.abs(mean / se) > stats.t.ppf(1 - ALPHA_HOLM / 2, n - 1)).mean())
    mean0, se0 = draw(0.0)
    t90 = stats.t.ppf(0.95, n - 1)
    equivalence = float(((mean0 - t90 * se0 > -DELTA) & (mean0 + t90 * se0 < DELTA)).mean())
    half_width = float((stats.t.ppf(0.975, n - 1) * se0).mean())
    return {'n': n, 'half_width_95': half_width, 'power_at_delta': power, 'equivalence_if_zero': equivalence}


# --- Sample-size rule of the question-status design ---------------------------------------------

STATUS_CANDIDATES = (120, 160, 200)
STATUS_ALPHA = 0.05 / 6      # two primary tests per model; fixed even if a model is removed by F2
STATUS_TARGET = 0.80
STATUS_SEED = 20261117
STATUS_DRAWS = 20_000


def sd_upper(sd: float, n: int, level: float = 0.20) -> float:
    """Upper confidence bound of a standard deviation estimated from n items (one-sided, 1 - level)."""
    return float(sd * np.sqrt((n - 1) / stats.chi2.ppf(level, n - 1)))


def power_at(effect: float, sd: float, n: int, alpha: float) -> float:
    """P(two-sided one-sample t test at level alpha rejects mean = 0 | true mean = effect), noncentral t."""
    df, ncp = n - 1, effect * np.sqrt(n) / sd
    crit = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))


def tost_probability(limit: float, sd: float, n: int, alpha: float, seed, true_mean: float = 0.0,
                     draws: int = STATUS_DRAWS) -> float:
    """P(both one-sided t tests at level alpha reject, i.e. TOST p < alpha | true mean), by simulation."""
    x = np.random.default_rng(seed).normal(true_mean, sd, size=(draws, n))
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(n)
    crit = stats.t.ppf(1 - alpha, n - 1)
    return float((((mean + limit) / se > crit) & ((mean - limit) / se < -crit)).mean())


def tost_probability_exact(limit: float, sd: float, n: int, alpha: float, true_mean: float = 0.0) -> float:
    """The same probability by numerical integration over the sample SD; used to validate the simulation.

    The sample mean is N(true_mean, sd^2 / n) and independent of the sample SD s, with
    (n - 1) s^2 / sd^2 ~ chi2(n - 1). TOST passes iff -limit + h < mean < limit - h, h = crit * s / sqrt(n).
    """
    from scipy import integrate
    df, se = n - 1, sd / np.sqrt(n)
    crit = stats.t.ppf(1 - alpha, df)

    def integrand(u):
        h = crit * sd * np.sqrt(u / df) / np.sqrt(n)
        if h >= limit:
            return 0.0
        return (stats.norm.cdf((limit - h - true_mean) / se)
                - stats.norm.cdf((-limit + h - true_mean) / se)) * stats.chi2.pdf(u, df)
    u_max = df * (limit * np.sqrt(n) / (crit * sd)) ** 2      # beyond this the interval is empty
    lo, hi = stats.chi2.ppf(1e-12, df), min(u_max, stats.chi2.ppf(1 - 1e-12, df))
    return float(integrate.quad(integrand, lo, hi, limit=200)[0]) if hi > lo else 0.0


def status_sample_size(inputs: dict) -> dict:
    """Apply the sample-size rule to {model: {'sd': item SD of D, 'n': items, 'bound': b}}.

    Uses only standard deviations, item counts and the fixed bounds.
    """
    if not inputs:
        raise ValueError('sample-size planning requires at least one model')
    table = {}
    for index, model in enumerate(sorted(inputs)):
        sd, n, limit = inputs[model]['sd'], inputs[model]['n'], inputs[model]['bound']
        upper = sd_upper(sd, n)
        table[model] = {'sd': sd, 'n': n, 'sd_upper80': upper, 'bound': limit, 'candidates': [
            {'N': N, 'power': power_at(limit, upper, N, STATUS_ALPHA),
             'equivalence': tost_probability(limit, upper, N, STATUS_ALPHA, [STATUS_SEED, index, N])}
            for N in STATUS_CANDIDATES]}
    chosen, shortfalls = None, []
    for position, N in enumerate(STATUS_CANDIDATES):
        rows = {model: t['candidates'][position] for model, t in table.items()}
        if all(r['power'] >= STATUS_TARGET and r['equivalence'] >= STATUS_TARGET for r in rows.values()):
            chosen = N
            break
    if chosen is None:
        chosen = STATUS_CANDIDATES[-1]
        shortfalls = [f'{model}: {name} {row[name]:.2f}' for model, t in table.items()
                      for row in [t['candidates'][-1]] for name in ('power', 'equivalence')
                      if row[name] < STATUS_TARGET]
    return {'alpha': STATUS_ALPHA, 'target': STATUS_TARGET, 'seed': STATUS_SEED, 'draws': STATUS_DRAWS,
            'candidates': list(STATUS_CANDIDATES), 'models': table, 'N': chosen, 'shortfalls': shortfalls}


def status_checkpoint(stored: dict) -> dict:
    """Apply the frozen F2 stopping rule before planning on variances."""
    from analyze_status import EXPLORATORY_CONFIGS, EXPLORATORY_RUN, bound

    raw = {key: e for key, e in stored['configurations'].items() if key.endswith('/raw')}
    binding = stored['run'] == EXPLORATORY_RUN and stored['stage'] == 'exploratory'
    if binding and (set(raw) != EXPLORATORY_CONFIGS or any(e['n_items'] != 120 for e in raw.values())):
        raise ValueError('checkpoint requires all three raw configurations on the 120 planned items')
    failed = sorted(key for key, e in raw.items() if not e['admission']['F2_manipulation']) if binding else []
    out = {'run': stored['run'], 'input_stage': stored['stage'], 'binding': binding,
           'F2_failed': failed, 'decision': ('stop' if len(failed) >= 2 else 'go') if binding else 'illustration'}
    if out['decision'] == 'stop':
        return {**out, 'N': None, 'shortfalls': []}
    inputs = {key.split('/')[0]: {'sd': e['summary']['spec']['sd'], 'n': e['summary']['spec']['n'], 'bound': bound(key)}
              for key, e in raw.items() if key not in failed}
    return {**out, **status_sample_size(inputs)}


def status_main(run: str, check: bool) -> None:
    stored = json.loads((STUDY / 'results' / f'{run}.json').read_text())
    out = status_checkpoint(stored)
    path = STUDY / 'results' / f'sample_size_{run}.json'
    text = json.dumps(out, indent=1) + '\n'
    if check:
        if not out['binding'] or path.read_text() != text:
            raise SystemExit(f'stored {path.name} differs or is not a binding checkpoint')
        return
    if out['binding']:            # an illustration on other runs is printed, never stored
        path.write_text(text)
    if out['decision'] == 'stop':
        print(f"Stop: F2 failed for {', '.join(out['F2_failed'])}; no confirmation N.")
        return
    if out['F2_failed']:
        print(f"Removed before confirmation by F2: {', '.join(out['F2_failed'])}")
    for model, t in out['models'].items():
        print(f"{model}: SD {t['sd']:.3f} from {t['n']} items, upper-80% SD {t['sd_upper80']:.3f}, bound {t['bound']:.3f}")
        for row in t['candidates']:
            print(f"  N={row['N']}: power {row['power']:.3f}, equivalence {row['equivalence']:.3f}")
    print(f"N = {out['N']}" + ('' if out['binding'] else ' (illustration only: not the exploratory run)')
          + (f"; short of {STATUS_TARGET}: {', '.join(out['shortfalls'])}" if out['shortfalls'] else ''))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run', help='analysed pilot run whose item-level variability is used')
    parser.add_argument('--format', default='raw')
    parser.add_argument('--design', default='scope', choices=('scope', 'status'),
                        help='scope: precision simulation of the first study; status: sample-size rule')
    parser.add_argument('--check', action='store_true', help='compare with the stored status checkpoint')
    args = parser.parse_args()
    if args.design == 'status':
        return status_main(args.run, args.check)
    if args.check:
        parser.error('--check requires --design status')
    pilot = json.loads((STUDY / 'results' / f'{args.run}.json').read_text())
    rng = np.random.default_rng(SEED)
    out = {'pilot': args.run, 'delta': DELTA, 'alpha': ALPHA_HOLM, 'simulations': SIMULATIONS, 'models': {}}
    for key, entry in pilot['configurations'].items():
        if not key.endswith('/' + args.format):
            continue
        s = entry['all']['d_qud']
        n0, sd = s['n'], s['sd']
        sd_upper = sd * np.sqrt((n0 - 1) / stats.chi2.ppf(0.2, n0 - 1))
        out['models'][key] = {'pilot_n': n0, 'pilot_sd': sd, 'sd_upper80': float(sd_upper),
                              'observed_sd': [simulate(sd, n, rng) for n in CANDIDATES],
                              'upper_sd': [simulate(sd_upper, n, rng) for n in CANDIDATES]}
    path = STUDY / 'results' / f'precision_{args.run}.json'
    path.write_text(json.dumps(out, indent=1) + '\n')
    for key, m in out['models'].items():
        print(f"{key}: pilot SD {m['pilot_sd']:.2f}, upper-80% SD {m['sd_upper80']:.2f}")
        for label in ('observed_sd', 'upper_sd'):
            for row in m[label]:
                print(f"  {label:11s} n={row['n']:2d} half-width {row['half_width_95']:.2f} "
                      f"power {row['power_at_delta']:.2f} equivalence {row['equivalence_if_zero']:.2f}")


if __name__ == '__main__':
    main()
