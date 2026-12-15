"""Audit of the stored raw records against the materials, the manifests and the reported results.

Runs on whatever of study/data/{pilot,confirm} exists. No model is called. The
primary estimate is recomputed here with separate code that shares nothing
with analyze.py except the input files.
"""
import hashlib
import json
import math
import statistics
import sys
import unittest
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / 'src'))

import materials  # noqa: E402

RUNS = {'pilot': 'dev', 'confirm': 'conf', 'confirm_cpu': 'conf'}
CHAT_HEAD = materials.CHAT_INSTRUCTION + '\n\n'


def records(run):
    manifest = json.loads((STUDY / 'data' / run / 'manifest.json').read_text())
    for info in manifest['runs']:
        path = STUDY / 'data' / run / info['records']
        yield info, path, [json.loads(line) for line in path.read_text().splitlines()]


class Evidence(unittest.TestCase):
    def runs(self):
        found = [run for run in RUNS if (STUDY / 'data' / run / 'manifest.json').exists()]
        self.assertTrue(found, 'no run directory to audit')
        return found

    def test_hashes_and_completeness(self):
        for run in self.runs():
            planned = [t['trial_id'] for t in materials.trials(RUNS[run])]
            for info, path, rows in records(run):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), info['records_sha256'], path.name)
                # Every planned trial appears exactly once, in the planned order, and was scored.
                self.assertEqual([r['trial_id'] for r in rows], planned, path.name)
                self.assertEqual({r['status'] for r in rows}, {'ok'}, path.name)
                self.assertEqual((info['planned'], info['ok'], info['error']), (len(planned), len(planned), 0))

    def test_recorded_prompts_are_the_planned_prompts(self):
        for run in self.runs():
            planned = {t['trial_id']: t for t in materials.trials(RUNS[run])}
            for info, path, rows in records(run):
                for r in rows:
                    dialogue = planned[r['trial_id']]['dialogue']
                    if info['format'] == 'raw':
                        self.assertEqual(r['prefix'], dialogue + ' The')
                    else:
                        self.assertIn(CHAT_HEAD + dialogue, r['prefix'])
                        self.assertTrue(r['prefix'].endswith('The'))
                        self.assertEqual(r['prefix'].count(dialogue), 1)

    def test_log_odds_follow_from_token_log_probabilities(self):
        for run in self.runs():
            for info, path, rows in records(run):
                for r in rows:
                    total = {k: math.fsum(s['logprob'] for s in v['steps']) for k, v in r['scores'].items()}
                    self.assertAlmostEqual(total['sg'] - total['pl'], r['log_odds_sg'], places=9)
                    for v in r['scores'].values():
                        for s in v['steps']:
                            self.assertLessEqual(s['logprob'], 1e-9)
                            # No scored token may be more probable than the recorded most probable token.
                            self.assertLessEqual(s['logprob'], s['top'][0]['logprob'] + 1e-9)

    def test_independent_recomputation_of_the_primary_estimate(self):
        for run in self.runs():
            stored_path = STUDY / 'results' / f'{run}.json'
            if not stored_path.exists():
                self.skipTest(f'{run} has not been analysed')
            stored = json.loads(stored_path.read_text())['configurations']
            for info, path, rows in records(run):
                lo = {(r['item_id'], r['context']): r['log_odds_sg'] for r in rows if r['target'] == 'amb'}
                effects = [((lo[i, 'S1'] - lo[i, 'D1']) + (lo[i, 'S2'] - lo[i, 'D2'])) / 2
                           for i in sorted({item for item, _ in lo})]
                mean = statistics.fmean(effects)
                half = 0.0
                if len(effects) > 1:
                    from scipy import stats
                    half = stats.t.ppf(0.975, len(effects) - 1) * statistics.stdev(effects) / math.sqrt(len(effects))
                s = stored[f"{info['model']}/{info['format']}"]['all']['d_qud']
                self.assertEqual(s['n'], len(effects))
                self.assertAlmostEqual(s['mean'], mean, places=9)
                self.assertAlmostEqual(s['ci95'][0], mean - half, places=9)
                self.assertAlmostEqual(s['ci95'][1], mean + half, places=9)
                self.assertEqual(s['positive'], sum(e > 0 for e in effects))

    def test_development_and_confirmation_items_are_disjoint(self):
        dev, conf = materials.load_items('dev'), materials.load_items('conf')
        for field in ('subj_sg', 'obj_sg', 'verb_past', 'setting'):
            self.assertFalse({i[field] for i in dev} & {i[field] for i in conf}, field)
        if (STUDY / 'data' / 'pilot' / 'manifest.json').exists():
            for _, _, rows in records('pilot'):
                self.assertTrue(all(r['item_id'].startswith('D') for r in rows))


if __name__ == '__main__':
    unittest.main()


def manuscript_sources():
    """The hand-written .tex files of the manuscript (not generated/ or styles/)."""
    root = STUDY.parent / 'manuscript'
    return sorted(p for p in root.rglob('*.tex')
                  if p.relative_to(root).parts[0] not in ('generated', 'styles', 'build'))


@unittest.skipUnless((STUDY.parent / 'manuscript' / 'main.tex').exists(), 'manuscript not in this repository')
class Manuscript(unittest.TestCase):
    """The prose may only cite numbers that the generator produced."""

    def test_every_cited_number_exists(self):
        import re
        paper = STUDY.parent / 'manuscript'
        defined = set(re.findall(r'res@([^\\]+)\\endcsname', (paper / 'generated' / 'numbers.tex').read_text()))
        cited = set()
        for path in manuscript_sources():
            cited |= set(re.findall(r'\\R\{([^}]+)\}', path.read_text()))
        self.assertTrue(cited)
        self.assertFalse(sorted(cited - defined), 'cited but not generated')

    def test_every_citation_has_a_reference(self):
        import re
        paper = STUDY.parent / 'manuscript'
        keys = set(re.findall(r'@\w+\{([^,]+),', (paper / 'references.bib').read_text()))
        cited = set()
        for path in manuscript_sources():
            for group in re.findall(r'\\cite[pt]?(?:\[[^\]]*\])*\{([^}]+)\}', path.read_text()):
                cited |= {key.strip() for key in group.split(',')}
        self.assertFalse(sorted(cited - keys), 'cited but missing from references.bib')
        self.assertFalse(sorted(keys - cited), 'in references.bib but never cited')

    def test_every_reference_has_a_literature_record(self):
        import json, re
        root = STUDY.parent
        keys = set(re.findall(r'@\w+\{([^,]+),', (root / 'manuscript' / 'references.bib').read_text()))
        records = [json.loads(line) for line in (root / 'literature' / 'references.jsonl').read_text().splitlines() if line]
        self.assertEqual(sorted(r['key'] for r in records), sorted(keys))
        for r in records:
            self.assertTrue(r['link'] and r['access'] and r['cited_for'], r['key'])
            self.assertTrue(r['verification']['status'] and r['verification']['checked_on'], r['key'])
        for r in records:
            self.assertEqual(r['local_pdf'], f"literature/{r['category']}/{r['key']}.pdf", r['key'])
        self.assertEqual({r['category'] for r in records}, {'theory', 'human-processing', 'lm-scope', 'lm-methods'})
        import subprocess
        tracked = subprocess.run(['git', '-C', str(root), 'ls-files', 'literature'], capture_output=True, text=True)
        if tracked.returncode == 0:
            self.assertFalse([f for f in tracked.stdout.splitlines() if f.lower().endswith('.pdf')], 'no PDF under literature/ is committed')


STATUS_RUNS = {'status_pilot': 'dev', 'status_dev120': 'conf', materials.STATUS_CONFIRM: materials.STATUS_CONFIRM}


class StatusEvidence(unittest.TestCase):
    """Audit of stored runs of the question-status design (Experiment 2)."""

    def test_records_match_manifest_plan_and_prompts(self):
        found = [run for run in STATUS_RUNS if (STUDY / 'data' / run / 'manifest.json').exists()]
        if not found:
            self.skipTest('no status run stored')
        for run in found:
            planned = {t['trial_id']: t for t in materials.status_trials(STATUS_RUNS[run])}
            for info, path, rows in records(run):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), info['records_sha256'], path.name)
                self.assertEqual([r['trial_id'] for r in rows], list(planned), path.name)
                if run == materials.STATUS_CONFIRM:
                    self.assertLessEqual({r['status'] for r in rows}, {'ok', 'error'}, path.name)
                    self.assertEqual(sum(r['status'] == 'ok' for r in rows), info['ok'], path.name)
                    self.assertEqual(sum(r['status'] == 'error' for r in rows), info['error'], path.name)
                else:
                    self.assertEqual({r['status'] for r in rows}, {'ok'}, path.name)
                for r in rows:
                    if r['status'] == 'error':
                        self.assertTrue(r['error'])
                        continue
                    trial = planned[r['trial_id']]
                    check = trial['kind'] == 'check'
                    if info['format'] == 'raw':
                        self.assertEqual(r['prefix'], trial['dialogue'] + ('' if check else ' The'))
                    else:
                        shown = trial['dialogue'].removesuffix('\nLee:') if check else trial['dialogue']
                        self.assertEqual(r['prefix'].count(shown), 1)
                        self.assertTrue(r['prefix'].endswith('Lee:' if check else 'The'))
                    self.assertEqual(set(r['scores']), {'yes', 'no'} if check else {'sg', 'pl'})
                    if not check:
                        total = {k: math.fsum(s['logprob'] for s in v['steps']) for k, v in r['scores'].items()}
                        self.assertAlmostEqual(total['sg'] - total['pl'], r['log_odds_sg'], places=9)

    def test_independent_recomputation_of_the_status_contrast(self):
        found = [run for run in STATUS_RUNS if (STUDY / 'results' / f'{run}.json').exists()]
        if not found:
            self.skipTest('no status run analysed')
        for run in found:
            stored = json.loads((STUDY / 'results' / f'{run}.json').read_text())['configurations']
            for info, path, rows in records(run):
                lo = {(r['item_id'], r['context']): r['log_odds_sg'] for r in rows
                      if r['target'] == 'amb' and r['status'] == 'ok'}
                items = sorted({item for item, _ in lo})

                def contrast(i, kind):
                    try:
                        return sum(lo[i, f'{kind}S{w}'] - lo[i, f'{kind}D{w}'] for w in '12') / 2
                    except KeyError:
                        return None

                def difference(i, lag):
                    live, replaced = contrast(i, 'L' + lag), contrast(i, 'R' + lag)
                    return live - replaced if live is not None and replaced is not None else None

                for lag, name in (('s', 'spec_s'), ('l', 'spec_l')):
                    values = [v for i in items if (v := difference(i, lag)) is not None]
                    s = stored[f"{info['model']}/{info['format']}"]['summary'][name]
                    self.assertEqual(s['n'], len(values))
                    if len(values) >= 2:
                        self.assertAlmostEqual(s['mean'], statistics.fmean(values), places=9)
                        self.assertEqual(s['positive'], sum(v > 0 for v in values))
                entry = stored[f"{info['model']}/{info['format']}"]
                if run in ('status_pilot', materials.STATUS_CONFIRM):
                    self.assertIn(entry['category'], ('R+', 'R-', 'E', 'U'))
                else:
                    self.assertNotIn('category', entry)
                    self.assertNotIn('p_holm', entry)
                self.assertEqual(entry['admission']['passed'],
                                 all(entry['admission'][g] for g in ('F1_scored', 'F2_manipulation', 'F3_controls')))
                # The primary estimand: both lags pooled.
                pooled = [(short + long) / 2 for i in items
                          if (short := difference(i, 's')) is not None and (long := difference(i, 'l')) is not None]
                s = stored[f"{info['model']}/{info['format']}"]['summary']['spec']
                self.assertEqual(s['n'], len(pooled))
                if len(pooled) >= 2:
                    self.assertAlmostEqual(s['mean'], statistics.fmean(pooled), places=9)
                    self.assertAlmostEqual(s['sd'], statistics.stdev(pooled), places=9)
                    self.assertEqual(s['positive'], sum(v > 0 for v in pooled))
