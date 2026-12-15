"""Execute every planned trial for one item split and write immutable raw records.

    python3 study/src/run.py --split dev --run pilot --models llama3 qwen2.5 gemma3

One JSON line is written per planned trial, including failed ones. An existing
record file is never overwritten or resumed.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import materials
from runtime import MODELS, SERVER, Scorer, sha256_file, weights_path

DATA = Path(__file__).resolve().parents[1] / 'data'


def confirmation_runtime() -> dict:
    """Verify every pinned binary input before starting any confirmation model."""
    pins = materials.STATUS_CONFIRM_RUNTIME
    server = sha256_file(SERVER)
    if server != pins['server_sha256']:
        raise ValueError('confirmation server SHA-256 does not match the frozen pin')
    weights = {}
    for model, expected in pins['weights_sha256'].items():
        path, _ = weights_path(model)
        # Hash the bytes, not just the digest stored in the Ollama manifest.
        weights[model] = sha256_file(path)
        if weights[model] != expected:
            raise ValueError(f'confirmation {model} weight SHA-256 does not match the frozen pin')
    return {'server_sha256': server, 'weights_sha256': weights}


def prompt(scorer: Scorer, trial: dict, fmt: str) -> tuple[str, dict]:
    """Scored prefix and continuations of one trial in the given format."""
    dialogue, continuations = trial['dialogue'], trial['continuations']
    if trial.get('kind') == 'check':
        # The dialogue ends in "Lee:"; the first word of the reply is scored.
        if fmt == 'raw':
            return dialogue, continuations
        # Chat: the model's turn is started with the speaker label, as the continuation
        # trials start it with "The"; otherwise the model writes the label itself first.
        user = dialogue.removesuffix('\nLee:')
        return scorer.render_chat(f'{materials.CHECK_INSTRUCTION}\n\n{user}') + 'Lee:', continuations
    if fmt == 'raw':
        return dialogue + ' The', continuations
    return scorer.render_chat(f'{materials.CHAT_INSTRUCTION}\n\n{dialogue}') + 'The', continuations


def run_model(model: str, fmt: str, planned: list[dict], out_dir: Path, gpu_layers: int) -> dict:
    record_path = out_dir / f'{model}-{fmt}.jsonl'
    if record_path.exists():
        raise SystemExit(f'{record_path} exists; raw records are immutable')
    counts = {'planned': len(planned), 'ok': 0, 'error': 0}
    started = time.time()
    with Scorer(model, gpu_layers=gpu_layers) as scorer, open(record_path, 'x') as out:
        for trial in planned:
            record = {'model': model, 'format': fmt,
                      **{k: trial[k] for k in ('trial_id', 'item_id', 'context', 'target')}}
            try:
                record['prefix'], continuations = prompt(scorer, trial, fmt)
                scored = scorer.score(record['prefix'], continuations, chat=fmt == 'chat')
                record.update(status='ok', prefix_tokens=scored['prefix_tokens'], scores=scored['continuations'])
                if 'sg' in scored['continuations']:
                    record['log_odds_sg'] = (scored['continuations']['sg']['logprob']
                                             - scored['continuations']['pl']['logprob'])
            except Exception as error:  # recorded, never retried silently
                record.update(status='error', error=f'{type(error).__name__}: {error}')
            counts[record['status']] += 1
            out.write(json.dumps(record) + '\n')
            out.flush()
        info = {'model': model, 'ollama_name': ':'.join(MODELS[model]), 'weights_sha256': scorer.weights_digest,
                'format': fmt, 'vocab_size': scorer.vocab_size, 'server_build': scorer.build,
                'gpu_layers': gpu_layers, 'requests': scorer.calls}
    info.update(counts, seconds=round(time.time() - started, 1), records=record_path.name,
                records_sha256=sha256_file(record_path))
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True, choices=('dev', 'conf', materials.STATUS_CONFIRM))
    parser.add_argument('--run', required=True, help='name of the output directory under study/data')
    parser.add_argument('--design', default='scope', choices=('scope', 'status'),
                        help='scope: Experiment 1; status: Experiment 2')
    parser.add_argument('--models', nargs='+', default=list(MODELS))
    parser.add_argument('--formats', nargs='+', default=['raw'], choices=('raw', 'chat'))
    parser.add_argument('--items', nargs='*', help='restrict to these item ids (smoke tests only)')
    parser.add_argument('--gpu-layers', type=int, default=99)
    parser.add_argument('--reviewed-materials-sha256', help='hash recorded at the Study 2 confirmation freeze')
    args = parser.parse_args()

    confirmation = args.split == materials.STATUS_CONFIRM
    if confirmation:
        if (args.design != 'status' or args.run != materials.STATUS_CONFIRM or args.items is not None
                or args.models != list(MODELS) or args.formats != ['raw'] or args.gpu_layers != 99):
            parser.error('Study 2 confirmation requires the full status plan: all models in order, raw, GPU layers 99')
        if not args.reviewed_materials_sha256:
            parser.error('Study 2 confirmation requires the reviewed materials hash from the freeze record')
        if args.reviewed_materials_sha256 != sha256_file(materials.items_path(args.split)):
            parser.error('confirmation materials do not match the reviewed SHA-256')
        repo = DATA.parent.parent
        try:
            status = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True)
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(f'confirmation clean-tree preflight failed: {error}')
        if status:
            parser.error('Study 2 confirmation requires a clean working tree')
        try:
            verified_runtime = confirmation_runtime()
        except (OSError, ValueError, KeyError, StopIteration) as error:
            parser.error(f'confirmation runtime preflight failed: {error}')
    elif args.run == materials.STATUS_CONFIRM or args.reviewed_materials_sha256 is not None:
        parser.error('the confirmation run name and reviewed materials hash require the status_confirm split')

    planned = (materials.trials if args.design == 'scope' else materials.status_trials)(args.split)
    if args.items:
        planned = [trial for trial in planned if trial['item_id'] in args.items]
    out_dir = DATA / args.run  # an absolute path is used as given (smoke tests outside the repository)
    manifest_path = out_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if not confirmation and manifest_path.exists() else {
        'design': args.design, 'split': args.split, 'items': sorted({t['item_id'] for t in planned}),
        'planned_trials_per_model': len(planned),
        'server_sha256': verified_runtime['server_sha256'] if confirmation else sha256_file(SERVER),
        'materials_sha256': sha256_file(materials.items_path(args.split)), 'runs': []}
    if confirmation:
        manifest.update(verified_runtime, runtime_pins=materials.STATUS_CONFIRM_RUNTIME)
        if manifest['materials_sha256'] != args.reviewed_materials_sha256:
            parser.error('confirmation materials changed while preparing the run')
        freeze = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        manifest.update(trial_plan_sha256=materials.trial_plan_sha256(planned),
                        study1_bounds_sha256=sha256_file(DATA.parent / 'results' / 'confirm.json'),
                        git_commit=freeze, started_utc=datetime.now(timezone.utc).isoformat(),
                        python=sys.version, platform=platform.platform(), argv=sys.argv)
    out_dir.mkdir(parents=True, exist_ok=not confirmation)
    if confirmation:
        manifest_path.write_text(json.dumps(manifest, indent=1) + '\n')
    for model in args.models:
        for fmt in args.formats:
            info = run_model(model, fmt, planned, out_dir, args.gpu_layers)
            manifest['runs'].append(info)
            manifest_path.write_text(json.dumps(manifest, indent=1) + '\n')
            print(json.dumps(info))


if __name__ == '__main__':
    main()
