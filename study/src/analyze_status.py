"""Item-level analysis of the question-status design (Experiment 2).

    python3 study/src/analyze_status.py status_pilot            # write study/results/status_pilot.{json,md}
    python3 study/src/analyze_status.py status_pilot --check    # recompute both stored outputs

Items are the unit. Record files are verified against the manifest hashes.
Three things are kept apart: operational admission (F1-F3, from
check trials and control ordering), the statistical category of the primary
estimand (R+, R-, E, U), and the descriptors that interpretation draws on.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy import stats

import materials
from analyze import DELTA, STUDY, holm, summarize
from runtime import MODELS, sha256_file

WORDINGS = '12'
STATUS_LAG = ('Ls', 'Rs', 'Ll', 'Rl')
ALPHA = 0.05
GATE_ITEMS = 7          # of 8 items, pro rata
GATE_CHECK = 1.0        # nats
BOUND_CAP = DELTA       # an equivalence bound never exceeds the bound of the first study
FORM_CHECKS = ('check_sS', 'check_sD', 'check_lS', 'check_lD')
MATCHED_CELLS = ('LsS1', 'LsD1', 'RsS1', 'RsD1')   # the cells that also have control sentences
STAGES = {'dev': 'pilot', 'conf': 'exploratory', materials.STATUS_CONFIRM: 'confirmation'}
EXPLORATORY_RUN = 'status_dev120'
EXPLORATORY_CONFIGS = {f'{model}/raw' for model in MODELS}


def bound(key: str) -> float:
    """Equivalence bound for one model/format: half of its Study 1 contrast, capped."""
    study1 = json.loads((STUDY / 'results' / 'confirm.json').read_text())['configurations']
    return min(BOUND_CAP, 0.5 * study1[key]['all']['d_qud']['mean'])


def load(run: str) -> tuple[dict, dict, dict]:
    """Per configuration and item: continuation log-odds (all tokens and noun only) and reply-particle mass."""
    run_dir = STUDY / 'data' / run
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    if manifest.get('design') != 'status':
        raise SystemExit(f'{run} is not a run of the status design')
    split = manifest['split']
    confirmation = split == materials.STATUS_CONFIRM
    if split not in STAGES or confirmation != (run == materials.STATUS_CONFIRM):
        raise SystemExit(f'{run} has an unexpected item split: {split}')
    if confirmation:
        planned = materials.status_trials(split)
        configurations = [(info['model'], info['format']) for info in manifest['runs']]
        if (configurations != [(model, 'raw') for model in MODELS]
                or tuple(manifest['items']) != materials.STATUS_CONFIRM_IDS
                or manifest['planned_trials_per_model'] != len(planned)
                or manifest['materials_sha256'] != sha256_file(materials.items_path(split))
                or manifest.get('trial_plan_sha256') != materials.trial_plan_sha256(planned)
                or manifest.get('study1_bounds_sha256') != sha256_file(STUDY / 'results' / 'confirm.json')):
            raise SystemExit(f'{run} does not match the Study 2 confirmation plan')
    data, missing = {}, {}
    for info in manifest['runs']:
        path = run_dir / info['records']
        if sha256_file(path) != info['records_sha256']:
            raise SystemExit(f'{path} does not match its manifest hash')
        key = f"{info['model']}/{info['format']}"
        data[key] = {item_id: {'lo': {}, 'noun': {}, 'particle': {}} for item_id in manifest['items']}
        missing[key] = {'planned': 0, 'scored': 0}
        lines = path.read_text().splitlines()
        if confirmation and len(lines) != len(planned):
            raise SystemExit(f'{path} does not contain all planned trials')
        for index, line in enumerate(lines):
            r = json.loads(line)
            if confirmation and (
                    any(r[field] != planned[index][field] for field in ('trial_id', 'item_id', 'context', 'target'))
                    or (r['model'], r['format']) != (info['model'], info['format'])
                    or r['status'] not in ('ok', 'error')):
                raise SystemExit(f'{path}:{index + 1} does not match the planned trial')
            missing[key]['planned'] += 1
            if r['status'] != 'ok':
                continue
            missing[key]['scored'] += 1
            item = data[key][r['item_id']]
            if r['target'] == 'check':
                item['particle'][r['context']] = float(np.logaddexp(r['scores']['yes']['logprob'],
                                                                    r['scores']['no']['logprob']))
            else:
                item['lo'][r['context'], r['target']] = r['log_odds_sg']
                noun = {k: math.fsum(s['logprob'] for s in v['steps'][:-1]) for k, v in r['scores'].items()}
                item['noun'][r['context'], r['target']] = noun['sg'] - noun['pl']
        if missing[key]['planned'] != info['planned']:
            raise SystemExit(f'{path} has {missing[key]["planned"]} records, manifest plans {info["planned"]}')
        if confirmation and (missing[key]['scored'] != info['ok'] or info['error'] != info['planned'] - info['ok']):
            raise SystemExit(f'{path} scoring counts do not match the manifest')
    return data, missing, manifest


def mean_or_none(values: list) -> float | None:
    return float(np.mean(values)) if values and None not in values else None


def item_quantities(item: dict) -> dict:
    """Estimands of one item; None where a cell is missing."""
    lo, particle = item['lo'], item['particle']

    def contrast(table, kind):   # S - D, mean of the two wordings
        return mean_or_none([table[f'{kind}S{w}', 'amb'] - table[f'{kind}D{w}', 'amb']
                             if (f'{kind}S{w}', 'amb') in table and (f'{kind}D{w}', 'amb') in table else None
                             for w in WORDINGS])

    def difference(a, b):
        return a - b if a is not None and b is not None else None

    def mass(kind, forms='SD'):  # log[P(Yes)+P(No)], mean over the given forms and both wordings
        return mean_or_none([particle.get(f'{kind}{form}{w}') for form in forms for w in WORDINGS])

    def closed(answer, form):
        return mean_or_none([lo.get((f'{answer}{form}{w}', 'amb')) for w in WORDINGS])

    q = {f'd_{kind}': contrast(lo, kind) for kind in STATUS_LAG}
    q['d_L'] = mean_or_none([q['d_Ls'], q['d_Ll']])
    q['d_R'] = mean_or_none([q['d_Rs'], q['d_Rl']])
    q['spec_s'] = difference(q['d_Ls'], q['d_Rs'])
    q['spec_l'] = difference(q['d_Ll'], q['d_Rl'])
    # Primary: one balanced contrast of the sixteen core cells.
    q['spec'] = mean_or_none([q['spec_s'], q['spec_l']])
    q['het'] = difference(q['spec_s'], q['spec_l'])
    q['decay_R'] = difference(q['d_Rs'], q['d_Rl'])
    q['decay_L'] = difference(q['d_Ls'], q['d_Ll'])
    q['content'] = difference(closed('CY', 'S'), closed('CN', 'S'))
    q['form_vs_content'] = difference(closed('CN', 'S'), closed('CY', 'D'))
    q['check_s'] = difference(mass('Ls'), mass('Rs'))
    q['check_l'] = difference(mass('Ll'), mass('Rl'))
    for lag in 'sl':             # the same check for each question form separately (diagnostic)
        for form in 'SD':
            q[f'check_{lag}{form}'] = difference(mass(f'L{lag}', form), mass(f'R{lag}', form))
    q['check_closed'] = difference(mass('Ls'), mean_or_none(
        [particle.get(c) for c in materials.STATUS_CLOSED]))
    # Status interaction in the cells that also have control sentences (short lag, wording 1).
    for kind in ('amb', 'same', 'diff'):
        cells = [lo.get((c, kind)) for c in MATCHED_CELLS]
        q[f'matched_{kind}'] = (cells[0] - cells[1]) - (cells[2] - cells[3]) if None not in cells else None
    noun = {f'd_{kind}': contrast(item['noun'], kind) for kind in STATUS_LAG}
    q['noun_spec_s'] = difference(noun['d_Ls'], noun['d_Rs'])
    q['noun_spec_l'] = difference(noun['d_Ll'], noun['d_Rl'])
    q['controls_ordered'] = all((c, 'same') in lo and (c, 'diff') in lo and lo[c, 'same'] > lo[c, 'diff']
                                for c in MATCHED_CELLS)
    q['diff_wrong_sign'] = sum(lo.get((c, 'diff'), -1) > 0 for c in MATCHED_CELLS)
    q['same_wrong_sign'] = sum(lo.get((c, 'same'), 1) < 0 for c in MATCHED_CELLS)
    return q


MEASURES = ('d_Ls', 'd_Rs', 'd_Ll', 'd_Rl', 'd_L', 'd_R', 'spec_s', 'spec_l', 'spec', 'het', 'decay_R', 'decay_L',
            'content', 'form_vs_content', 'check_s', 'check_l', 'check_closed') + FORM_CHECKS + (
            'matched_amb', 'matched_same', 'matched_diff', 'noun_spec_s', 'noun_spec_l')


def tost_p(values: list, limit: float) -> float:
    """p value of two one-sided t tests of |mean| < limit: the larger of the two one-sided p values.

    H0 (lower): mean <= -limit, rejected for large (m + limit) / se.
    H0 (upper): mean >= +limit, rejected for small (m - limit) / se.
    """
    x = np.asarray([v for v in values if v is not None], dtype=float)
    n = len(x)
    if n < 2:
        return 1.0
    mean, se = x.mean(), x.std(ddof=1) / math.sqrt(n)
    if se == 0:
        return 0.0 if abs(mean) < limit else 1.0
    lower = stats.t.sf((mean + limit) / se, n - 1)
    upper = stats.t.cdf((mean - limit) / se, n - 1)
    return float(max(lower, upper))


def category(mean: float, p_reject: float, p_tost: float) -> str:
    """Statistical category of the primary estimand from the two Holm-adjusted p values.

    Depends on nothing else: neither admission nor the sign of the live contrast enters.
    """
    if p_reject < ALPHA:
        return 'R+' if mean > 0 else 'R-'
    return 'E' if p_tost < ALPHA else 'U'


def primary_holm(configs: dict, keys: list[str]) -> dict:
    """One Holm family over both primary tests for every model in the plan (§12.10)."""
    return holm({(key, test): p if math.isfinite(p) else 1.0 for key in keys for test, p in (
        ('difference', configs[key]['summary']['spec'].get('p_t', 1.0)),
        ('tost', configs[key]['tost_p']),
    )})


def by_form_diagnostic(per_item: dict) -> dict:
    """Post-pilot diagnostic, never a gate: the manipulation check for each lag and question form."""
    out = {}
    for measure in FORM_CHECKS:
        s = summarize([q[measure] for q in per_item.values()])
        out[measure] = {'mean': s.get('mean'), 'ci95': s.get('ci95'),
                        'items_at_least_1': sum(q[measure] is not None and q[measure] >= GATE_CHECK
                                                for q in per_item.values()),
                        'flag': bool('ci95' not in s or s['ci95'][0] < GATE_CHECK)}
    return out


def analyze(run: str) -> dict:
    data, missing, manifest = load(run)
    split = manifest['split']
    result = {'run': run, 'split': split, 'stage': STAGES[split], 'configurations': {}}
    exploratory = result['stage'] == 'exploratory'
    if run == EXPLORATORY_RUN:
        expected_items = [item['item_id'] for item in materials.load_items('conf')]
        if (not exploratory or len(expected_items) != 120 or manifest['items'] != sorted(expected_items)
                or set(data) != EXPLORATORY_CONFIGS or len(manifest['runs']) != len(EXPLORATORY_CONFIGS)
                or any(m['planned'] != 55 * len(expected_items) for m in missing.values())):
            raise SystemExit(f'{run} does not match the frozen 120-item raw-format plan')
    for key, items in data.items():
        per_item = {name: item_quantities(item) for name, item in sorted(items.items())}
        n = len(per_item)
        need = math.ceil(n * GATE_ITEMS / 8)

        def passing(measure):
            return sum(q[measure] is not None and q[measure] >= GATE_CHECK for q in per_item.values())
        limit = bound(key)
        summary = {m: summarize([q[m] for q in per_item.values()]) for m in MEASURES}
        entry = {'missing': missing[key], 'n_items': n, 'bound': limit, 'items': per_item, 'summary': summary,
                 'check_s_pass': passing('check_s'), 'check_l_pass': passing('check_l'),
                 'controls_ordered': sum(q['controls_ordered'] for q in per_item.values()),
                 'diff_wrong_sign': sum(q['diff_wrong_sign'] for q in per_item.values()),
                 'same_wrong_sign': sum(q['same_wrong_sign'] for q in per_item.values()),
                 'control_trials': n * len(MATCHED_CELLS),
                 'by_form': by_form_diagnostic(per_item)}
        # A. Operational admission: the gates fixed before the pilot.
        gates = {'F1_scored': bool(missing[key]['scored'] == missing[key]['planned']),
                 'F2_manipulation': bool(entry['check_s_pass'] >= need and entry['check_l_pass'] >= need),
                 'F3_controls': bool(entry['controls_ordered'] >= need)}
        entry['admission'] = {**gates, 'passed': all(gates.values())}
        if not exploratory:
            entry['tost_p'] = tost_p([q['spec'] for q in per_item.values()], limit)
            entry['tost_p_each_lag'] = max(tost_p([q[m] for q in per_item.values()], limit)
                                           for m in ('spec_s', 'spec_l'))
        result['configurations'][key] = entry
    if exploratory:
        return result
    # Pilot formats exercise the procedure independently; the frozen plan is raw only.
    for fmt in sorted({key.split('/')[1] for key in data}):
        keys = [key for key in data if key.endswith('/' + fmt)]
        configs = result['configurations']
        adjusted = primary_holm(configs, keys)
        each_lag = holm({k: configs[k]['tost_p_each_lag'] for k in keys})
        for k in keys:
            entry, s = configs[k], configs[k]['summary']
            reject, equivalent = adjusted[k, 'difference'], adjusted[k, 'tost']
            entry['p_holm'], entry['p_holm_tost'] = float(reject), float(equivalent)
            entry['category'] = category(s['spec']['mean'], reject, equivalent) if 'mean' in s['spec'] else 'U'
            entry['within_bound'] = bool(equivalent < ALPHA)
            # C. Descriptors for interpretation; none of them assigns the category.
            entry['descriptors'] = {
                'live_above_zero': bool(s['d_L'].get('ci95', [0])[0] > 0),
                'replaced_above_zero': bool(s['d_R'].get('ci95', [0])[0] > 0),
                'heterogeneity_p': s['het'].get('p_t'),
                'equivalent_at_each_lag': bool(each_lag[k] < ALPHA)}
    return result


def cell(s: dict) -> str:
    if 'mean' not in s:
        return 'n/a'
    return f"{s['mean']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] ({s['positive']}/{s['n']})"


def table(header: tuple, rows: list) -> list:
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(r) + ' |' for r in rows]


def yes_no(flag: bool) -> str:
    return 'yes' if flag else 'no'


NOTES = {
    'pilot': 'Pilot on development items: the categories exercise the procedure and are not evidence.',
    'exploratory': ('Study 1 items are development data for Study 2. This run checks scoring, manipulation and '
                    'control ordering and supplies item SDs for planning. No primary category is assigned.'),
    'confirmation': ('Confirmation on fresh items. Every category is reported whatever the admission checks show; '
                     'a model that fails F2 supports no conclusion about question status.'),
}


def report(result: dict) -> str:
    configs = result['configurations']
    lines = [f"# Question-status analysis of run `{result['run']}`", '',
             f"Item set `{result['split']}`, stage: {result['stage']}. {NOTES[result['stage']]}", '',
             'Cells: item mean in nats, 95% t interval over items, (items with a positive value / items).', '',
             '## A. Operational admission', '']
    rows = []
    for key, e in configs.items():
        s, g = e['summary'], e['admission']
        rows.append((key, f"{e['missing']['scored']}/{e['missing']['planned']}",
                     f"{e['check_s_pass']}/{e['n_items']}", f"{e['check_l_pass']}/{e['n_items']}",
                     cell(s['check_s']), cell(s['check_l']), cell(s['check_closed']),
                     f"{e['controls_ordered']}/{e['n_items']}", f"{e['diff_wrong_sign']}/{e['control_trials']}",
                     f"{e['same_wrong_sign']}/{e['control_trials']}",
                     *('pass' if g[k] else 'FAIL' for k in ('F1_scored', 'F2_manipulation', 'F3_controls'))))
    lines += table(('configuration', 'scored', 'check short ≥ 1', 'check long ≥ 1', 'M(L)−M(R) short',
                    'M(L)−M(R) long', 'M(L)−M(closed)', 'controls ordered', '*different* LO>0', '*same* LO<0',
                    'F1', 'F2', 'F3'), rows)

    lines += ['', 'By-form diagnostic (introduced after the pilot; not a gate). Mean of M(L)−M(R) with 95% interval, '
              'items at 1 nat or more; `!` marks a lower limit below 1 nat.', '']
    rows = []
    for key, e in configs.items():
        cells = []
        for measure in FORM_CHECKS:
            d = e['by_form'][measure]
            text = (f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] {d['items_at_least_1']}/{e['n_items']}"
                    if d['mean'] is not None else 'n/a')
            cells.append(text + (' !' if d['flag'] else ''))
        rows.append((key, *cells))
    lines += table(('configuration', 'short, S', 'short, D', 'long, S', 'long, D'), rows)

    if result['stage'] == 'exploratory':
        lines += ['', '## Pooled item-level variability for planning', '']
        lines += table(('configuration', 'items with all 16 core cells', 'SD (nats)'), [
            (key, str(s['n']), f"{s['sd']:.3f}" if 'sd' in s else 'n/a')
            for key, e in configs.items() for s in [e['summary']['spec']]])
        return '\n'.join(lines) + '\n'

    lines += ['', '## B. Statistical category of the primary estimand', '',
              'D = live − replaced S − D contrast, pooled over lags and wordings. '
              'One Holm adjustment covers both primary tests across models in each format. '
              'R+/R−: rejected; E: not rejected and inside the bound; U: neither.', '']
    rows = []
    for key, e in configs.items():
        s = e['summary']
        rows.append((key, cell(s['spec']), f"{e['p_holm']:.4f}", f"±{e['bound']:.2f}", f"{e['p_holm_tost']:.4f}",
                     e.get('category', 'n/a') + (', within bound' if e.get('within_bound') and
                                                 e.get('category', '').startswith('R') else '')))
    lines += table(('configuration', 'D', 'p Holm (D = 0)', 'bound', 'p Holm (TOST)', 'category'), rows)

    lines += ['', '## C. Descriptors for interpretation (never used to assign the category)', '']
    rows = []
    for key, e in configs.items():
        s, d = e['summary'], e.get('descriptors', {})
        heterogeneity_p = d.get('heterogeneity_p')
        f2_failed = 'manipulation check failed' if result['stage'] == 'confirmation' else 'FAIL'
        rows.append((key, cell(s['d_L']), cell(s['d_R']), yes_no(d.get('live_above_zero', False)),
                     yes_no(d.get('replaced_above_zero', False)), cell(s['het']),
                     f'{heterogeneity_p:.4f}' if heterogeneity_p is not None else 'n/a',
                     yes_no(d.get('equivalent_at_each_lag', False)),
                     'pass' if e['admission']['F2_manipulation'] else f2_failed))
    lines += table(('configuration', 'live contrast', 'replaced contrast', 'live > 0', 'replaced > 0',
                    'D(short) − D(long)', 'p heterogeneity', 'equivalent at each lag', 'F2'), rows)

    lines += ['', 'Status interaction where control sentences exist (short lag, wording 1):', '']
    lines += table(('configuration', 'ambiguous', '*the same N*', '*a different N*'),
                   [(key, *(cell(e['summary'][m]) for m in ('matched_amb', 'matched_same', 'matched_diff')))
                    for key, e in configs.items()])

    lines += ['', '## Secondary: S − D contrast by question status and lag', '']
    lines += table(('configuration', 'live, short', 'replaced, short', 'live − replaced, short',
                    'live (reinstated), long', 'replaced, long', 'live − replaced, long'),
                   [(key, *(cell(e['summary'][m]) for m in ('d_Ls', 'd_Rs', 'spec_s', 'd_Ll', 'd_Rl', 'spec_l')))
                    for key, e in configs.items()])

    lines += ['', '## Other secondary contrasts (descriptive)', '']
    lines += table(('configuration', 'replaced, short − long', 'live, short − long', 'content: S+Yes − S+No',
                    'S+No − D+Yes', 'noun only, short', 'noun only, long'),
                   [(key, *(cell(e['summary'][m]) for m in ('decay_R', 'decay_L', 'content', 'form_vs_content',
                                                             'noun_spec_s', 'noun_spec_l')))
                    for key, e in configs.items()])
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--check', action='store_true', help='compare with the stored result instead of writing')
    args = parser.parse_args()
    result = analyze(args.run)
    out = STUDY / 'results'
    text = json.dumps(result, indent=1) + '\n'
    markdown = report(result)
    if args.check:
        for suffix, expected in (('json', text), ('md', markdown)):
            if (out / f'{args.run}.{suffix}').read_text() != expected:
                raise SystemExit(f'stored {args.run}.{suffix} differs')
        return
    (out / f'{args.run}.json').write_text(text)
    (out / f'{args.run}.md').write_text(markdown)
    print(markdown)


if __name__ == '__main__':
    main()
