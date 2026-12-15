"""Generate every number, table and figure used by the manuscript.

    python3 study/src/report.py

Reads study/results/*.json and writes manuscript/generated/. The manuscript
contains no hand-typed result: prose uses the macros in numbers.tex, e.g.
\\R{llama3.raw.dqud.mean}.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'scopeshift-matplotlib'))

import matplotlib  # noqa: E402

matplotlib.use('pdf')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import materials  # noqa: E402
from analyze import DELTA, STUDY, load  # noqa: E402

OUT = STUDY.parent / 'manuscript' / 'generated'
MODELS = (('llama3', 'Llama 3 8B'), ('qwen2.5', 'Qwen2.5 7B'), ('gemma3', 'Gemma 3 12B'))


def tex_signed(x: float, digits: int = 2) -> str:
    return ('$-$' if round(x, digits) < 0 else '+') + f'{abs(x):.{digits}f}'


def pvalue(p: float) -> str:
    return '$<$.001' if p < 0.001 else f'{p:.3f}'.lstrip('0')


def cell(s: dict) -> str:
    return f"{tex_signed(s['mean'])} [{tex_signed(s['ci95'][0])}, {tex_signed(s['ci95'][1])}]"


def numbers(result: dict, prefix: str = '') -> dict:
    """Flat name -> string map of everything the prose may cite."""
    out = {}
    for key, e in result['configurations'].items():
        model, fmt = key.split('/')
        base = f'{prefix}{model}.{fmt}'
        a = e['all']
        out[f'{base}.items'] = str(e['n_items'])
        out[f'{base}.included'] = str(e['n_included'])
        out[f'{base}.scored'] = f"{e['missing']['scored']:,}".replace(',', '{,}')
        out[f'{base}.planned'] = f"{e['missing']['planned']:,}".replace(',', '{,}')
        out[f'{base}.anchorshold'] = str(e['anchors_hold'])
        out[f'{base}.gaptwo'] = str(e['gap_at_least_2'])
        neutral = [q['lo_neutral'] for q in e['items'].values()]
        out[f'{base}.neutralsg'] = str(sum(v > 0 for v in neutral))
        if 'mean' in a['d_explicit'] and a['d_explicit']['mean']:
            out[f'{base}.share'] = f"{100 * a['d_qud']['mean'] / a['d_explicit']['mean']:.0f}"
        if 'p_holm' in e:
            out[f'{base}.pholm'] = pvalue(e['p_holm'])
            out[f'{base}.evidence'] = e.get('evidence', 'n/a')
        for subset in ('all', 'included'):
            for measure, s in e[subset].items():
                if 'mean' not in s:
                    continue
                name = f"{base}.{measure.replace('_', '')}" + ('' if subset == 'all' else '.inc')
                out[f'{name}.mean'] = tex_signed(s['mean'])
                out[f'{name}.abs'] = f"{abs(s['mean']):.2f}"
                out[f'{name}.lo'] = tex_signed(s['ci95'][0])
                out[f'{name}.hi'] = tex_signed(s['ci95'][1])
                out[f'{name}.lo90'] = tex_signed(s['ci90'][0])
                out[f'{name}.hi90'] = tex_signed(s['ci90'][1])
                out[f'{name}.sd'] = f"{s['sd']:.2f}"
                out[f'{name}.pos'] = str(s['positive'])
                out[f'{name}.n'] = str(s['n'])
                out[f'{name}.dz'] = f"{s['dz']:.2f}"
                out[f'{name}.p'] = pvalue(s['p_t'])
                out[f'{name}.pw'] = pvalue(s['p_wilcoxon'])
    return out


def design_numbers() -> dict:
    conf, dev = materials.load_items('conf'), materials.load_items('dev')
    per_item = len(materials.trials('dev')) // len(dev)
    return {'design.items': str(len(conf) + len(dev)), 'design.confitems': str(len(conf)),
            'design.devitems': str(len(dev)), 'design.delta': f'{DELTA:.1f}', 'design.prompts': str(per_item),
            'design.conftrials': f'{per_item * len(conf):,}'.replace(',', '{,}'),
            'design.alltrials': f'{per_item * len(conf) * 6:,}'.replace(',', '{,}')}


def backend_numbers(gpu: dict, cpu: dict) -> dict:
    """Agreement between the Metal and CPU back ends on the raw-format confirmation run."""
    out = {}
    for model, _ in MODELS:
        key = f'{model}/raw'
        a, b = gpu['configurations'][key]['items'], cpu['configurations'][key]['items']
        diffs = np.array([abs(a[i]['d_qud'] - b[i]['d_qud']) for i in a])
        out[f'backend.{model}.maxdiff'] = f'{diffs.max():.2f}'
        out[f'backend.{model}.meandiff'] = f'{diffs.mean():.2f}'
    return out


def noun_only(run: str) -> dict:
    """Post hoc check: the question contrast scored on the noun tokens alone.

    The final scored token of every continuation is the agreeing verb
    (was / were); dropping it leaves the singular or plural noun. Computed for
    the ambiguous target and, for the ambiguity-specificity diagnostic,
    for *the same N*.
    """
    import math
    from analyze import summarize
    out = {}
    for model, _ in MODELS:
        lo = {}
        for line in (STUDY / 'data' / run / f'{model}-raw.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['target'] in ('amb', 'same'):
                noun = {k: math.fsum(step['logprob'] for step in v['steps'][:-1]) for k, v in r['scores'].items()}
                lo[r['item_id'], r['context'], r['target']] = noun['sg'] - noun['pl']
        items = sorted({item for item, _, _ in lo})

        def contrast(s1, d1, s2, d2, target='amb'):
            return [((lo[i, s1, target] - lo[i, d1, target]) + (lo[i, s2, target] - lo[i, d2, target])) / 2
                    for i in items]
        live, prior = contrast('S1', 'D1', 'S2', 'D2'), contrast('pS1', 'pD1', 'pS2', 'pD2')
        out[model] = {'d_qud': summarize(live), 'd_prior': summarize(prior),
                      'd_specific': summarize([a - b for a, b in zip(live, prior)]),
                      'd_same': summarize(contrast('S1', 'D1', 'S2', 'D2', 'same'))}
    return out


def ambiguity_specificity(result: dict) -> dict:
    """Post hoc diagnostic: Δ_QUD − Δ_same within items.

    *The same N* has only a shared-witness reading, so a question that acted on
    continuations only by selecting a reading of the reply would leave Δ_same
    near zero. Not a planned analysis and not corrected for multiplicity.
    """
    from analyze import summarize
    out = {}
    for key, e in result['configurations'].items():
        s = summarize([q['d_qud'] - q['d_same'] for q in e['items'].values()
                       if q['d_qud'] is not None and q['d_same'] is not None])
        name = f"ambsame.{key.replace('/', '.')}"
        out.update({f'{name}.mean': tex_signed(s['mean']), f'{name}.lo': tex_signed(s['ci95'][0]),
                    f'{name}.hi': tex_signed(s['ci95'][1]), f'{name}.pos': str(s['positive'])})
    return out


def control_signs(run: str) -> dict:
    """Post hoc: explicit control sentences whose log-odds have the unexpected sign.

    The check LO(same) > LO(diff) is an ordering of two sentences. It can hold
    while *a different N* is followed more probably by the singular (LO > 0) or
    *the same N* by the plural (LO < 0). Returns, per configuration and control
    sentence, the items with the unexpected sign in the neutral context ('n'),
    after at least one distributive ('d'), shared-object ('s') or any ('q')
    question, the number of such item-by-question trials, and the items that
    have the expected sign in the neutral context but not after a
    shared-object ('flips') or distributive ('flipd') question.
    """
    cells, _ = load(run)
    out = {}
    for key, items in cells.items():
        for target, sign in (('diff', 1), ('same', -1)):
            wrong = {item: {c: sign * lo[(c, target)] > 0 for c in materials.ANCHOR_CONTEXTS}
                     for item, lo in items.items()}

            def count(contexts, neutral_ok=False):
                return sum(any(w[c] for c in contexts) and not (neutral_ok and w['N']) for w in wrong.values())
            out[key, target] = {
                'n': count(('N',)), 'd': count(('D1', 'D2')), 's': count(('S1', 'S2')),
                'q': count(materials.QUD_CONTEXTS),
                'trials': sum(w[c] for w in wrong.values() for c in materials.QUD_CONTEXTS),
                'flips': count(('S1', 'S2'), neutral_ok=True), 'flipd': count(('D1', 'D2'), neutral_ok=True)}
    return out


def table_signs(signs: dict, fmt: str) -> str:
    return '\n'.join(f'{label} & ' + ' & '.join(str(signs[f'{model}/{fmt}', target][k])
                                                for target in ('diff', 'same') for k in ('n', 'd', 's'))
                     + r' \\' for model, label in MODELS) + '\n'


def case_numbers(run: str, key: str, item: str) -> dict:
    """Log-odds of the two control sentences of one item, for citing a single case in the prose."""
    lo = load(run)[0][key][item]
    return {f"case.{key.replace('/', '.')}.{item.lower()}.{context.lower()}.{target}": tex_signed(lo[(context, target)])
            for context in materials.ANCHOR_CONTEXTS for target in ('same', 'diff')}


def order_numbers() -> dict:
    """Largest change of a trial's log-odds when it is preceded by different trials."""
    run_dir = STUDY / 'data' / 'order_check'
    if not run_dir.exists():
        return {}
    worst = 0.0
    for path in sorted(run_dir.glob('*.jsonl')):
        full = {}
        for line in (STUDY / 'data' / 'confirm' / path.name).read_text().splitlines():
            r = json.loads(line)
            full[r['trial_id']] = r['log_odds_sg']
        for line in path.read_text().splitlines():
            r = json.loads(line)
            worst = max(worst, abs(r['log_odds_sg'] - full[r['trial_id']]))
    return {'order.maxdiff': f'{worst:.3f}'}


def precision_numbers() -> dict:
    data = read('precision_pilot')
    if not data:
        return {}
    models = data['models'].values()
    sds = [m['pilot_sd'] for m in models]
    by_n = {n: [row['power_at_delta'] for m in models for row in m['observed_sd'] if row['n'] == n] for n in (60, 120)}
    low60 = sorted(by_n[60])[:2]       # the two models with the least power
    low120 = sorted(by_n[120])[:2]
    return {'pilot.sdmin': f'{min(sds):.1f}', 'pilot.sdmax': f'{max(sds):.1f}',
            'pilot.power60': f'{100 * max(low60):.0f}',
            'pilot.power120lo': f'{100 * min(low120):.0f}', 'pilot.power120hi': f'{100 * max(low120):.0f}'}


def write_numbers(table: dict) -> None:
    lines = ['% Generated by study/src/report.py. Do not edit.',
             r'\newcommand{\R}[1]{\csname res@#1\endcsname}']
    for name, value in sorted(table.items()):
        lines.append(rf'\expandafter\def\csname res@{name}\endcsname{{{value}}}')
    (OUT / 'numbers.tex').write_text('\n'.join(lines) + '\n')


def rows(result: dict, fmt: str, build) -> str:
    return '\n'.join(f'{label} & ' + ' & '.join(build(result['configurations'][f'{model}/{fmt}'])) + r' \\'
                     for model, label in MODELS) + '\n'


def table_validation(result: dict) -> str:
    return rows(result, 'raw', lambda e: [
        cell(e['all']['gap']), f"{e['gap_at_least_2']}", f"{e['n_included']}", f"{e['anchors_hold']}",
        cell(e['all']['d_explicit']), f"{e['all']['d_explicit']['positive']}"])


def table_primary(result: dict, fmt: str) -> str:
    return rows(result, fmt, lambda e: [
        cell(e['all']['d_qud']), f"{e['all']['d_qud']['positive']}", f"{e['all']['d_qud']['dz']:.2f}",
        pvalue(e['p_holm']), cell(e['all']['d_qud_w1']), cell(e['all']['d_qud_w2'])])


def table_controls(result: dict, fmt: str) -> str:
    return rows(result, fmt, lambda e: [cell(e['all'][m]) for m in ('d_prior', 'd_specific', 'd_same', 'd_diff')])


def table_sensitivity(result: dict, cpu: dict | None, noun: dict) -> str:
    def build(e):
        s = e['all']['d_qud']
        cells = [cell(e['included']['d_qud']) + f" ({e['n_included']})",
                 f"[{tex_signed(s['boot95'][0])}, {tex_signed(s['boot95'][1])}]", pvalue(s['p_wilcoxon'])]
        return cells
    lines = []
    for model, label in MODELS:
        cells = build(result['configurations'][f'{model}/raw'])
        cells.append(cell(noun[model]['d_qud']))
        cells.append(cell(cpu['configurations'][f'{model}/raw']['all']['d_qud']) if cpu else '--')
        lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')
    return '\n'.join(lines) + '\n'


def figure_contexts(run: str, path: Path) -> None:
    """Mean log-odds by question type for the ambiguous target and both control sentences."""
    cells, _ = load(run)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True)
    styles = {'same': ('#1b6ca8', 's', '-', 'the same N'), 'amb': ('#111111', 'o', '-', 'a N (ambiguous)'),
              'diff': ('#c0392b', '^', '-', 'a different N')}
    for row, fmt in enumerate(('raw', 'chat')):
        for ax, (model, label) in zip(axes[row], MODELS):
            items = cells[f'{model}/{fmt}']
            for target, (color, marker, line, name) in styles.items():
                means, errs = [], []
                for pair in (('D1', 'D2'), ('N',), ('S1', 'S2')):
                    values = np.array([np.mean([lo[(c, target)] for c in pair]) for lo in items.values()])
                    means.append(values.mean())
                    errs.append(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
                ax.errorbar(range(3), means, yerr=errs, color=color, marker=marker, ls=line, ms=4, lw=1.1,
                            capsize=2, label=name)
            ax.axhline(0, color='0.75', lw=0.6)
            ax.set_xticks(range(3), ['D question', 'neutral', 'S question'], fontsize=7)
            ax.set_xlim(-0.3, 2.3)
            ax.set_title(f"{label}, {'plain text' if fmt == 'raw' else 'chat'}", fontsize=8)
            ax.tick_params(axis='y', labelsize=7)
        axes[row][0].set_ylabel('log-odds singular vs. plural', fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, metadata={'CreationDate': None})
    plt.close(fig)


def figure_items(result: dict, path: Path) -> None:
    """Item-level effects of the live and the prior question, plain-text format."""
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    rng = np.random.default_rng(1)
    series = (('d_qud', '#1b6ca8', 'live question'), ('d_prior', '#c0392b', 'prior question'))
    for x, (model, label) in enumerate(MODELS):
        e = result['configurations'][f'{model}/raw']
        for offset, (measure, color, name) in zip((-0.2, 0.2), series):
            values = np.array([q[measure] for q in e['items'].values()])
            ax.scatter(x + offset + rng.uniform(-0.09, 0.09, len(values)), values, s=4, color=color, alpha=0.25, lw=0)
            s = e['all'][measure]
            ax.errorbar([x + offset], [s['mean']], yerr=[[s['mean'] - s['ci95'][0]], [s['ci95'][1] - s['mean']]],
                        color='black', marker='D', ms=3, capsize=3, lw=1.0, zorder=3)
            ax.scatter([], [], s=12, color=color, label=name if x == 0 else None)
    ax.axhline(0, color='0.3', lw=0.7)
    ax.set_xticks(range(3), [label for _, label in MODELS], fontsize=7)
    ax.set_ylabel('S $-$ D contrast per item (nats)', fontsize=7)
    ax.tick_params(axis='y', labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, metadata={'CreationDate': None})
    plt.close(fig)


STATUS_CATEGORY = {'R+': 'status effect', 'R-': 'reverse status effect', 'E': 'equivalent', 'U': 'inconclusive'}


def integer(n: int) -> str:
    return f'{n:,}'.replace(',', '{,}')


def status_numbers(result: dict, sample: dict | None) -> dict:
    """Numbers of the question-status confirmation, prefixed 'status.'."""
    configs = result['configurations']
    first = next(iter(configs.values()))
    out = {'status.items': str(first['n_items']),
           'status.trialsperitem': str(first['missing']['planned'] // first['n_items']),
           'status.trials': integer(first['missing']['planned']),
           'status.alltrials': integer(sum(e['missing']['planned'] for e in configs.values()))}
    for key, e in configs.items():
        base = f"status.{key.split('/')[0]}"
        out.update({f'{base}.scored': integer(e['missing']['scored']), f'{base}.bound': f"{e['bound']:.2f}",
                    f'{base}.pholm': pvalue(e['p_holm']), f'{base}.pholmtost': pvalue(e['p_holm_tost']),
                    f'{base}.ptost': pvalue(e['tost_p']), f'{base}.hetp': pvalue(e['descriptors']['heterogeneity_p']),
                    f'{base}.checkspass': str(e['check_s_pass']), f'{base}.checklpass': str(e['check_l_pass']),
                    f'{base}.ordered': str(e['controls_ordered']),
                    f'{base}.ratio': f"{e['summary']['d_R']['mean'] / e['summary']['d_L']['mean']:.2f}"})
        for measure, s in e['summary'].items():
            name = f"{base}.{measure.replace('_', '')}"
            out.update({f'{name}.mean': tex_signed(s['mean']), f'{name}.abs': f"{abs(s['mean']):.2f}",
                        f'{name}.lo': tex_signed(s['ci95'][0]), f'{name}.hi': tex_signed(s['ci95'][1]),
                        f'{name}.pos': str(s['positive']), f'{name}.p': pvalue(s['p_t'])})
    if sample:
        rows_n = [c for m in sample['models'].values() for c in m['candidates'] if c['N'] == sample['N']]
        out.update({'status.devitems': str(next(iter(sample['models'].values()))['n']),
                    'status.powermin': f"{min(c['power'] for c in rows_n):.2f}",
                    'status.equivmin': f"{min(c['equivalence'] for c in rows_n):.2f}"})
    return out


def table_status_primary(result: dict) -> str:
    def build(e):
        within = e['category'] in ('R+', 'R-') and e.get('within_bound')
        label = STATUS_CATEGORY[e['category']] + (', within bound' if within else '')
        return [cell(e['summary']['spec']), str(e['summary']['spec']['positive']), f"$\\pm${e['bound']:.2f}",
                pvalue(e['p_holm']), pvalue(e['p_holm_tost']), label]
    return rows(result, 'raw', build)


def table_status_controls(result: dict) -> str:
    return rows(result, 'raw', lambda e: [cell(e['summary'][m]) for m in ('matched_amb', 'matched_same', 'matched_diff')])


def figure_status(result: dict, path: Path) -> None:
    """S - D contrast after the ambiguous sentence by question status and lag."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    series = (('L', '#1b6ca8', 'o', 'live'), ('R', '#c0392b', '^', 'replaced'))
    for ax, (model, label) in zip(axes, MODELS):
        e = result['configurations'][f'{model}/raw']['summary']
        for offset, (status, color, marker, name) in zip((-0.06, 0.06), series):
            cells = [e[f'd_{status}{lag}'] for lag in 'sl']
            means = [s['mean'] for s in cells]
            errs = [[s['mean'] - s['ci95'][0] for s in cells], [s['ci95'][1] - s['mean'] for s in cells]]
            ax.errorbar([offset, 1 + offset], means, yerr=errs, color=color, marker=marker, ms=4, lw=1.1,
                        capsize=2, label=name)
        ax.axhline(0, color='0.75', lw=0.6)
        ax.set_xticks([0, 1], ['short lag', 'long lag'], fontsize=7)
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(label, fontsize=8)
        ax.tick_params(axis='y', labelsize=7)
    axes[0].set_ylabel('S $-$ D contrast (nats)', fontsize=7)
    axes[0].legend(fontsize=6, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, metadata={'CreationDate': None})
    plt.close(fig)


# Confirmation items shown in Appendix A: every twelfth item from C01, plus C16,
# which Appendix C discusses. The full lists are in study/materials/.
APPENDIX_CONF_STEP = 12
APPENDIX_CONF_EXTRA = ('C16',)


def appendix_items() -> str:
    """All development frames and a systematic sample of the confirmation frames, as running text."""
    def entry(i):
        return f"{i['item_id']}~\\emph{{Every {i['subj_sg']} {i['verb_past']} {i['article']} {i['obj_sg']}}} ({i['setting']})"
    dev = materials.load_items('dev')
    conf = materials.load_items('conf')
    sample = [i for k, i in enumerate(conf) if k % APPENDIX_CONF_STEP == 0 or i['item_id'] in APPENDIX_CONF_EXTRA]
    return (f"\\paragraph{{Development items.}} " + '; '.join(entry(i) for i in dev) + '.\n\n'
            + f"\\paragraph{{Confirmation items (sample).}} " + '; '.join(entry(i) for i in sample) + '.\n')


def read(name: str) -> dict | None:
    path = STUDY / 'results' / f'{name}.json'
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = design_numbers()
    table.update(precision_numbers())
    (OUT / 'appendix_items.tex').write_text(appendix_items())
    pilot, confirm, cpu = read('pilot'), read('confirm'), read('confirm_cpu')
    if pilot:
        table.update(numbers(pilot, 'pilot.'))
    if confirm:
        table.update(numbers(confirm))
        (OUT / 'table_validation.tex').write_text(table_validation(confirm))
        (OUT / 'table_primary_raw.tex').write_text(table_primary(confirm, 'raw'))
        (OUT / 'table_primary_chat.tex').write_text(table_primary(confirm, 'chat'))
        (OUT / 'table_controls_raw.tex').write_text(table_controls(confirm, 'raw'))
        (OUT / 'table_controls_chat.tex').write_text(table_controls(confirm, 'chat'))
        noun = noun_only('confirm')
        (OUT / 'table_sensitivity.tex').write_text(table_sensitivity(confirm, cpu, noun))
        for model, measures in noun.items():
            for measure, summary in measures.items():
                name = f"noun.{model}.{measure.replace('_', '')}"
                table.update({f'{name}.mean': tex_signed(summary['mean']), f'{name}.lo': tex_signed(summary['ci95'][0]),
                              f'{name}.hi': tex_signed(summary['ci95'][1]), f'{name}.pos': str(summary['positive'])})
        table.update(ambiguity_specificity(confirm))
        table.update(order_numbers())
        signs = control_signs('confirm')
        (OUT / 'table_signs_raw.tex').write_text(table_signs(signs, 'raw'))
        (OUT / 'table_signs_chat.tex').write_text(table_signs(signs, 'chat'))
        for (key, target), counts in signs.items():
            table.update({f"sign.{key.replace('/', '.')}.{target}.{k}": str(v) for k, v in counts.items()})
        table['sign.trials'] = str(len(materials.QUD_CONTEXTS) * len(materials.load_items('conf')))
        table.update(case_numbers('confirm', 'qwen2.5/chat', 'C16'))
        figure_contexts('confirm', OUT / 'fig_contexts.pdf')
        figure_items(confirm, OUT / 'fig_items.pdf')
    if confirm and cpu:
        table.update(numbers(cpu, 'cpu.'))
        table.update(backend_numbers(confirm, cpu))
    status = read(materials.STATUS_CONFIRM)
    if status:
        table.update(status_numbers(status, read('sample_size_status_dev120')))
        (OUT / 'table_status_primary.tex').write_text(table_status_primary(status))
        (OUT / 'table_status_controls.tex').write_text(table_status_controls(status))
        figure_status(status, OUT / 'fig_status.pdf')
    write_numbers(table)
    print(f'wrote {len(table)} numbers to {OUT}')


if __name__ == '__main__':
    main()
