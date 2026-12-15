"""B3: is the ambiguous reply itself more surprising after the shared-object question?

    python analysis/exploratory/b3_surprisal.py --dry-run     # prompts only, no model is called
    python analysis/exploratory/b3_surprisal.py --score       # author's machine: weights and server needed
    python analysis/exploratory/b3_surprisal.py --analyze     # after --score

Exploratory and post hoc (B3). For the 120 confirmation items of
Experiment 1, in the live contexts N, D1, D2, S1 and S2, the prompt is the dialogue up to "Lee:"
and the scored string is the ambiguous target sentence itself (" Every artist sketched a
statue."), plain-text format only. Prompts come from the frozen study/src/materials.py and
scoring from the frozen study/src/runtime.py; neither is changed. New records go to
analysis/exploratory/data/b3/, never overwritten, with the SHA-256 of the records, the weights
and the server binary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from common import MODELS, OUT, SEED, STUDY, load_run, sha256_file, summarize, write_csv

sys.path.insert(0, str(STUDY / 'src'))
import materials  # noqa: E402  (frozen; read only)

CONTEXTS = ('N', 'D1', 'D2', 'S1', 'S2')
PAIRS = (('S1', 'D1'), ('S2', 'D2'))
DATA = Path(__file__).resolve().parent / 'data' / 'b3'
GPU_LAYERS = 99
# MODELS.md: weight files and the server binary of the Experiment 1 runs.
WEIGHTS_SHA256 = {'llama3': '6a0746a1ec1aef3e7ec53868f220ff6e389f6f8ef87a01d77c96807de94ca2aa',
                  'qwen2.5': '2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730',
                  'gemma3': '13576eb6dd8d9d04b4da04d015ff343968628d3c2984195569d9d3585651d4f1'}
EXP1_SERVER_SHA256 = '00089aaa72646759fbaae9fa38ab0e47a984b40cf9e3d544dcea9db455d4e154'
NOTE = ('In the prior configuration the target sentence is not an indirect answer to the S question, '
        'so this path cannot explain Delta_prior.')


def plan() -> list[dict]:
    """Every planned trial: prefix up to 'Lee:' and the ambiguous target sentence, in fixed order."""
    items = materials.load_items('conf')
    planned = []
    for index, item in enumerate(items):
        donor = items[(index + 1) % len(items)]
        for context in CONTEXTS:
            planned.append({'trial_id': f'{item["item_id"]}-{context}-target', 'item_id': item['item_id'],
                            'context': context, 'prefix': materials.dialogue(context, item, donor),
                            'continuation': ' ' + materials.target('amb', item)})
    return planned


def check_plan(planned: list[dict]) -> dict:
    """Counts, and agreement with the prompts of the frozen confirmation run."""
    exp1 = load_run('confirm')[('llama3', 'raw')]
    if len(planned) != 120 * len(CONTEXTS):
        raise SystemExit(f'{len(planned)} trials planned, expected {120 * len(CONTEXTS)}')
    for trial in planned:
        scored_prefix = exp1[trial['item_id']][(trial['context'], 'amb')]['prefix']
        if trial['prefix'] + trial['continuation'] + ' The' != scored_prefix:
            raise SystemExit(f'{trial["trial_id"]}: prompt differs from the confirmation record')
    serial = json.dumps(planned, sort_keys=True, separators=(',', ':')).encode()
    return {'trials': len(planned), 'items': len({t['item_id'] for t in planned}), 'contexts': list(CONTEXTS),
            'plan_sha256': hashlib.sha256(serial).hexdigest(), 'matches_confirm_prompts': True}


def preconditions() -> list[str]:
    """Reasons why scoring cannot run on this machine; empty if it can."""
    import runtime  # noqa: E402  (frozen; read only)
    problems = []
    if not runtime.SERVER.exists():
        problems.append(f'no llama.cpp server at {runtime.SERVER}')
    for model, expected in WEIGHTS_SHA256.items():
        try:
            path, _ = runtime.weights_path(model)
        except (OSError, StopIteration, KeyError) as error:
            problems.append(f'{model}: no Ollama manifest ({type(error).__name__})')
            continue
        if not path.exists():
            problems.append(f'{model}: no weight file at {path}')
        elif sha256_file(path) != expected:
            problems.append(f'{model}: weight SHA-256 differs from MODELS.md')
    return problems


def dry_run() -> None:
    planned = plan()
    summary = check_plan(planned)
    write_csv('b3_dryrun.csv', [{k: t[k] for k in ('trial_id', 'item_id', 'context', 'prefix', 'continuation')}
                                for t in planned])
    (OUT / 'b3_dryrun.json').write_text(json.dumps({**summary, 'note': NOTE}, ensure_ascii=False, indent=1))
    problems = preconditions()
    print('B3 dry run:', summary['trials'], 'prompts, plan', summary['plan_sha256'][:12],
          '| scoring possible here' if not problems else '| scoring not possible here: ' + '; '.join(problems))


def score() -> None:
    import runtime  # noqa: E402
    problems = preconditions()
    if problems:
        raise SystemExit('cannot score: ' + '; '.join(problems))
    planned = plan()
    summary = check_plan(planned)
    DATA.mkdir(parents=True, exist_ok=True)
    server = sha256_file(runtime.SERVER)
    manifest = {'analysis': 'B3 target-sentence log-probabilities (exploratory)', **summary,
                'server_sha256': server, 'server_matches_experiment_1': server == EXP1_SERVER_SHA256, 'runs': []}
    for model in MODELS:
        path = DATA / f'{model}-raw.jsonl'
        if path.exists():
            raise SystemExit(f'{path} exists; records are never overwritten')
        started, counts = time.time(), {'planned': len(planned), 'ok': 0, 'error': 0}
        with runtime.Scorer(model, gpu_layers=GPU_LAYERS) as scorer, open(path, 'x') as out:
            for trial in planned:
                record = {'model': model, 'format': 'raw', **{k: trial[k] for k in ('trial_id', 'item_id', 'context')},
                          'prefix': trial['prefix'], 'continuation': trial['continuation']}
                try:
                    scored = scorer.score(trial['prefix'], {'target': trial['continuation']})
                    record.update(status='ok', prefix_tokens=scored['prefix_tokens'],
                                  target=scored['continuations']['target'])
                except Exception as error:  # recorded, never retried silently
                    record.update(status='error', error=f'{type(error).__name__}: {error}')
                counts[record['status']] += 1
                out.write(json.dumps(record) + '\n')
            info = {'model': model, 'weights_sha256': sha256_file(scorer.path), 'server_build': scorer.build,
                    'vocab_size': scorer.vocab_size, 'gpu_layers': GPU_LAYERS, 'requests': scorer.calls}
        info.update(counts, seconds=round(time.time() - started, 1), records=path.name,
                    records_sha256=sha256_file(path))
        manifest['runs'].append(info)
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print('B3 scored:', [(r['model'], r['ok'], r['error']) for r in manifest['runs']])


def analyze_records(data: Path) -> tuple[list[dict], list[dict]] | None:
    """Per-model summary and item rows from the B3 records in data; None if there are none."""
    manifest_path = data / 'manifest.json'
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    exp1 = load_run('confirm')
    rows, item_rows = [], []
    for info in manifest['runs']:
        path = data / info['records']
        if sha256_file(path) != info['records_sha256']:
            raise SystemExit(f'{path} does not match its manifest hash')
        logp = {}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record['status'] == 'ok':
                logp[(record['item_id'], record['context'])] = float(record['target']['logprob'])
        model, items = info['model'], exp1[(info['model'], 'raw')]
        surp, dq = [], []
        for item, cells in sorted(items.items(), key=lambda kv: int(kv[0][1:])):
            if not all((item, c) in logp for c in CONTEXTS):
                continue
            surp.append(float(np.mean([-logp[(item, s)] + logp[(item, d)] for s, d in PAIRS])))
            dq.append(float(np.mean([cells[(s, 'amb')]['log_odds_sg'] - cells[(d, 'amb')]['log_odds_sg']
                                     for s, d in PAIRS])))
            item_rows.append({'model': model, 'item': item, 'dsurp': surp[-1], 'dq': dq[-1]})
        surp, dq = np.array(surp), np.array(dq)
        rho, p_rho = stats.spearmanr(surp, dq)
        X = np.column_stack([np.ones(len(surp)), surp])
        alpha, gamma = np.linalg.lstsq(X, dq, rcond=None)[0]
        rows.append({'model': model, 'n': len(surp), **{f'dsurp_{k}': v for k, v in summarize(surp, SEED).items()
                                                        if k in ('mean', 'ci95_lo', 'ci95_hi', 'median')},
                     'spearman_rho': float(rho), 'p_spearman': float(p_rho), 'alpha': float(alpha),
                     'gamma': float(gamma), 'dq_mean': float(dq.mean()),
                     'intercept_change': float(alpha - dq.mean())})
    return rows, item_rows


def analyze() -> None:
    result = analyze_records(DATA)
    if result is None:
        print('B3 analysis skipped: no records in', DATA)
        return
    rows, item_rows = result
    write_csv('b3_items.csv', item_rows)
    write_csv('b3_summary.csv', rows)
    (OUT / 'b3.json').write_text(json.dumps({'analysis': 'B3 target-sentence surprisal (exploratory, post hoc)',
                                             'note': NOTE, 'summary': rows}, ensure_ascii=False, indent=1))
    print('B3 analysis done:', [(r['model'], round(r['spearman_rho'], 3)) for r in rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--score', action='store_true')
    mode.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        dry_run()
    elif args.score:
        score()
    else:
        analyze()


if __name__ == '__main__':
    main()
