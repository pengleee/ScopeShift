"""Offline tests: materials, semantic labels and analysis arithmetic. No model is called."""
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import analyze  # noqa: E402
import materials  # noqa: E402
import semantics  # noqa: E402


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


class Materials(unittest.TestCase):
    def test_design_size(self):
        self.assertEqual(len(materials.load_items('dev')), 8)
        self.assertEqual(len(materials.load_items('conf')), 120)
        for split, n in (('dev', 8), ('conf', 120)):
            planned = materials.trials(split)
            self.assertEqual(len(planned), 21 * n)
            self.assertEqual(len({t['trial_id'] for t in planned}), 21 * n)

    def test_no_lexical_material_is_shared_between_items(self):
        items = materials.load_items()
        for field in ('subj_sg', 'obj_sg', 'verb_past', 'setting'):
            self.assertEqual(len({item[field] for item in items}), len(items), field)

    def test_qud_pairs_are_lexically_matched_and_never_name_the_object(self):
        for item in materials.load_items():
            for d, s in (('D1', 'S1'), ('D2', 'S2')):
                dq, sq = words(materials.question(d, item)), words(materials.question(s, item))
                # Same content words; only the auxiliary frame and the verb's tense differ.
                frame = {'did', 'was', 'there', 'that', item['verb_base'], item['verb_past']}
                self.assertEqual(sorted(set(dq) - frame), sorted(set(sq) - frame), item['item_id'])
                for q in (dq, sq):
                    self.assertNotIn(item['obj_sg'], q)
                    self.assertNotIn(item['obj_pl'], q)

    def test_target_string_is_constant_across_contexts(self):
        for trial in materials.trials('conf'):
            item = next(i for i in materials.load_items('conf') if i['item_id'] == trial['item_id'])
            self.assertTrue(trial['dialogue'].endswith('Lee: ' + materials.target(trial['target'], item)))
            self.assertEqual(trial['continuations'], {'sg': f" {item['obj_sg']} was", 'pl': f" {item['obj_pl']} were"})

    def test_prior_question_concerns_another_item(self):
        items = materials.load_items('conf')
        for index, item in enumerate(items):
            text = materials.dialogue('pS1', item, items[(index + 1) % len(items)])
            self.assertNotIn(item['subj_pl'], text)
            self.assertIn(f'And what happened {item["setting"]}?', text)


class Semantics(unittest.TestCase):
    def test_labels(self):
        self.assertTrue(all(semantics.check().values()))


class Analysis(unittest.TestCase):
    def cells(self, shift):
        lo = {('N', 'amb'): 0.0, ('N', 'same'): 4.0, ('N', 'diff'): -3.0, ('ES', 'amb'): 2.0, ('ED', 'amb'): -2.0}
        for w in '12':
            lo[('S' + w, 'amb')], lo[('D' + w, 'amb')] = shift, 0.0
            lo[('pS' + w, 'amb')], lo[('pD' + w, 'amb')] = shift / 2, 0.0
            for c in ('S' + w, 'D' + w):
                lo[(c, 'same')], lo[(c, 'diff')] = 4.0, -3.0
        return lo

    def test_item_quantities(self):
        q = analyze.item_quantities(self.cells(1.0))
        self.assertEqual((q['gap'], q['d_qud'], q['d_prior'], q['d_specific'], q['d_explicit']), (7.0, 1.0, 0.5, 0.5, 4.0))
        self.assertTrue(q['included'] and q['anchors_hold'])
        self.assertAlmostEqual(q['neutral_index'], 3 / 7)

    def test_missing_cell_propagates_as_none(self):
        lo = self.cells(1.0)
        del lo[('S2', 'amb')]
        q = analyze.item_quantities(lo)
        self.assertIsNone(q['d_qud'])
        self.assertIsNone(q['d_specific'])
        self.assertEqual(q['d_qud_w1'], 1.0)

    def test_summary_and_classification(self):
        s = analyze.summarize([0.9, 1.1, 1.0, 1.2, 0.8])
        self.assertAlmostEqual(s['mean'], 1.0)
        self.assertTrue(s['ci95'][0] > 0 and s['positive'] == 5)
        explicit = {'ci95': [1.0, 2.0]}
        self.assertEqual(analyze.classify(s, 0.001, explicit), 'positive')
        null = analyze.summarize([0.05, -0.05, 0.02, -0.02, 0.0, 0.01])
        self.assertEqual(analyze.classify(null, 0.9, explicit), 'meaningful null')
        self.assertEqual(analyze.classify(null, 0.9, {'ci95': [-1.0, 2.0]}), 'inconclusive')
        wide = analyze.summarize([2.0, -2.0, 1.5, -1.0])
        self.assertEqual(analyze.classify(wide, 0.8, explicit), 'inconclusive')

    def test_holm(self):
        adjusted = analyze.holm({'a': 0.01, 'b': 0.04, 'c': 0.03})
        self.assertAlmostEqual(adjusted['a'], 0.03)
        self.assertAlmostEqual(adjusted['c'], 0.06)
        self.assertAlmostEqual(adjusted['b'], 0.06)


class StatusConfirmationRuntime(unittest.TestCase):
    """Exercise the real confirmation entry point without starting a server."""

    def setUp(self):
        import run
        self.runner = run
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name) / 'study' / 'data'
        self.output = self.data / materials.STATUS_CONFIRM
        self.pins = materials.STATUS_CONFIRM_RUNTIME
        self.paths = {model: self.data / f'{model}.gguf' for model in self.pins['weights_sha256']}
        self.digests = {run.SERVER: self.pins['server_sha256'],
                        **{self.paths[m]: h for m, h in self.pins['weights_sha256'].items()}}
        original_hash = run.sha256_file
        self.digests[self.data.parent / 'results' / 'confirm.json'] = original_hash(
            run.DATA.parent / 'results' / 'confirm.json')

        def digest(path):
            return self.digests[path] if path in self.digests else original_hash(path)

        def start_patch(*args, **kwargs):
            patcher = patch.object(*args, **kwargs)
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            return mocked

        args = ['run.py', '--split', 'status_confirm', '--design', 'status', '--run', 'status_confirm',
                '--reviewed-materials-sha256', original_hash(materials.items_path(materials.STATUS_CONFIRM))]
        start_patch(sys, 'argv', args)
        start_patch(run, 'DATA', self.data)
        start_patch(run, 'sha256_file', side_effect=digest)
        # Metadata still claims the expected digest even when file bytes disagree.
        self.resolve = start_patch(run, 'weights_path', side_effect=lambda m: (
            self.paths[m], self.pins['weights_sha256'][m]))
        start_patch(run, 'Scorer', side_effect=AssertionError('a test must never create a scorer'))
        start_patch(run.subprocess, 'Popen', side_effect=AssertionError('a test must never start a process'))

        def git_output(command, **kwargs):
            if command[-2:] == ['rev-parse', 'HEAD']:
                return 'f' * 40 + '\n'
            self.assertEqual(command[-2:], ['status', '--porcelain'])
            return ''

        self.git = start_patch(run.subprocess, 'check_output', side_effect=git_output)
        start_patch(run.platform, 'platform', return_value='offline-test-platform')
        self.score = start_patch(run, 'run_model')

    def test_pins_match_exploratory_environment(self):
        environment = json.loads((Path(__file__).resolve().parents[1] /
                                  'data/status_dev120/environment.json').read_text())['preflight']
        self.assertEqual(self.pins['server_sha256'], environment['server_sha256'])
        self.assertEqual(self.pins['weights_sha256'],
                         {m: w['sha256'] for m, w in environment['weights'].items()})

    def test_dirty_tree_refuses_before_runtime_hashing_or_scoring(self):
        self.git.side_effect = None
        for status in (' M README.md\n', '?? untracked.txt\n'):
            with self.subTest(status=status):
                self.git.return_value = status
                error = StringIO()
                with patch.object(self.runner, 'confirmation_runtime') as runtime:
                    with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                        self.runner.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('requires a clean working tree', error.getvalue())
                self.git.assert_called_with(
                    ['git', '-C', str(self.data.parent.parent), 'status', '--porcelain'], text=True)
                runtime.assert_not_called()
                self.resolve.assert_not_called()
                self.score.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_server_mismatch_refuses_before_any_scoring(self):
        self.digests[self.runner.SERVER] = '0' * 64
        error = StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
            self.runner.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('server SHA-256 does not match', error.getvalue())
        self.resolve.assert_not_called()
        self.score.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_each_weight_mismatch_refuses_before_any_scoring(self):
        for model, path in self.paths.items():
            with self.subTest(model=model):
                self.digests[path] = '0' * 64
                error = StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                    self.runner.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(f'{model} weight SHA-256 does not match', error.getvalue())
                self.score.assert_not_called()
                self.assertFalse(self.output.exists())
                self.digests[path] = self.pins['weights_sha256'][model]

    def test_matching_runtime_records_pins_before_scoring_and_cannot_resume(self):
        def stub(model, fmt, planned, out_dir, gpu_layers):
            manifest = json.loads((out_dir / 'manifest.json').read_text())
            self.assertEqual(manifest['runtime_pins'], self.pins)
            self.assertEqual(manifest['server_sha256'], self.pins['server_sha256'])
            self.assertEqual(manifest['weights_sha256'], self.pins['weights_sha256'])
            self.assertEqual(manifest['git_commit'], 'f' * 40)
            self.assertEqual(manifest['trial_plan_sha256'], materials.trial_plan_sha256(planned))
            self.assertEqual((len(planned), fmt, gpu_layers), (11_000, 'raw', 99))
            self.assertEqual([call.args[0] for call in self.resolve.call_args_list], list(self.paths))
            return {'model': model, 'format': fmt}

        self.score.side_effect = stub
        with redirect_stdout(StringIO()):
            self.runner.main()
        self.assertEqual(self.score.call_count, 3)
        before = (self.output / 'manifest.json').read_bytes()
        self.score.reset_mock()
        with self.assertRaises(FileExistsError):
            self.runner.main()
        self.score.assert_not_called()
        self.assertEqual((self.output / 'manifest.json').read_bytes(), before)


class StatusDesign(unittest.TestCase):
    """Follow-up design (Experiment 2)."""

    def test_design_size_and_order(self):
        planned = materials.status_trials('dev')
        self.assertEqual(len(planned), 55 * 8)
        self.assertEqual(len({t['trial_id'] for t in planned}), len(planned))
        per_item = [t for t in planned if t['item_id'] == 'D01']
        self.assertEqual(sum(t['kind'] == 'continuation' for t in per_item), 33)
        self.assertEqual(sum(t['kind'] == 'check' for t in per_item), 22)

    def test_confirmation_materials_and_order(self):
        fresh = materials.load_items(materials.STATUS_CONFIRM)
        self.assertEqual([row['item_id'] for row in fresh], [f'C{i}' for i in range(201, 401)])
        items = materials.load_items() + fresh
        for field in ('item_id', 'subj_sg', 'subj_pl', 'obj_sg', 'obj_pl', 'verb_base', 'verb_past', 'setting'):
            values = [item[field].strip().casefold() for item in items]
            self.assertTrue(all(values), field)
            self.assertEqual(len(set(values)), len(values), field)

        planned = materials.status_trials(materials.STATUS_CONFIRM)
        pattern = [(t['context'], t['target'], t['kind']) for t in materials.status_trials('dev')[:55]]
        self.assertEqual(len(planned), 11_000)
        self.assertEqual(len({t['trial_id'] for t in planned}), len(planned))
        for i, item in enumerate(fresh):
            block = planned[i * 55:(i + 1) * 55]
            self.assertEqual({t['item_id'] for t in block}, {item['item_id']})
            self.assertEqual([(t['context'], t['target'], t['kind']) for t in block], pattern)
            self.assertIn(item['article'], ('a', 'an'))
            self.assertFalse({item['obj_sg'], item['obj_pl']} & set(words(item['setting'])))

    def test_confirmation_entry_point_requires_the_reviewed_full_plan(self):
        from contextlib import redirect_stderr
        from io import StringIO
        import run
        args = ['run.py', '--split', 'status_confirm', '--design', 'status', '--run', 'status_confirm']
        for suffix, reason in (([], 'reviewed materials hash'),
                               (['--reviewed-materials-sha256', '0' * 64], 'do not match'),
                               (['--items', 'C201'], 'full status plan'),
                               (['--formats', 'chat'], 'full status plan')):
            err = StringIO()
            with patch.object(sys, 'argv', args + suffix), redirect_stderr(err), self.assertRaises(SystemExit):
                run.main()
            self.assertIn(reason, err.getvalue())

    def test_question_string_position_and_status_words_are_constant(self):
        for item in materials.load_items('dev'):
            for form in 'SD':
                for w in '12':
                    asked = 'Dana: ' + materials.question(form + w, item)
                    tails = {}
                    for kind in ('Ls', 'Rs', 'Ll', 'Rl', 'CY'):
                        text = materials.status_dialogue(f'{kind}{form}{w}', item)
                        self.assertTrue(text.startswith(asked), kind)     # same string, same position
                        tails[kind] = text[len(asked):]
                    # Lag is matched between live and replaced: the same side exchange or none.
                    self.assertEqual(materials.SIDE_EXCHANGE in tails['Ll'], materials.SIDE_EXCHANGE in tails['Rl'])
                    self.assertNotIn(materials.SIDE_EXCHANGE, tails['Ls'] + tails['Rs'])
            # The words that set the status do not depend on the question form.
            for kind in ('Ls', 'Rs', 'Ll', 'Rl'):
                for w in '12':
                    s = materials.status_dialogue(f'{kind}S{w}', item)
                    d = materials.status_dialogue(f'{kind}D{w}', item)
                    self.assertEqual(s.replace(materials.question('S' + w, item), ''),
                                     d.replace(materials.question('D' + w, item), ''))

    def test_contexts_never_name_the_object_and_fillers_carry_no_number_cue(self):
        cues = {'each', 'every', 'all', 'some', 'something', 'anything', 'one', 'two', 'several', 'many', 'same',
                'different', 'single', 'both'}
        filler = ' '.join(materials.STATUS_TAIL.values()) + ' ' + ' '.join(materials.CLOSING_ANSWER.values())
        self.assertFalse(cues & set(words(filler)))
        for item in materials.load_items() + materials.load_items(materials.STATUS_CONFIRM):
            for context in materials.STATUS_CORE + materials.STATUS_CLOSED:
                text = words(materials.status_dialogue(context, item))
                self.assertNotIn(item['obj_sg'], text)
                self.assertNotIn(item['obj_pl'], text)

    def test_reinstatement_does_not_repeat_the_question_form(self):
        tail = materials.STATUS_TAIL['Ll'].replace(materials.SIDE_EXCHANGE, '')
        self.assertEqual(words(tail), ['dana', 'so', 'back', 'to', 'my', 'question', 'lee'])

    def test_check_trials_stop_at_the_reply(self):
        for t in materials.status_trials('dev'):
            if t['kind'] == 'check':
                self.assertTrue(t['dialogue'].endswith('\nLee:'))
                self.assertEqual(t['continuations'], {'yes': ' Yes', 'no': ' No'})

    def test_estimands(self):
        import analyze_status
        lo, particle = {}, {}
        base = {'Ls': 1.0, 'Rs': 0.4, 'Ll': 0.9, 'Rl': 0.1}
        for kind, effect in base.items():
            for w in '12':
                lo[f'{kind}S{w}', 'amb'], lo[f'{kind}D{w}', 'amb'] = effect, 0.0
                for form in 'SD':
                    particle[f'{kind}{form}{w}'] = -1.0 if kind[0] == 'L' else -4.0
        for w in '12':
            lo[f'CYS{w}', 'amb'], lo[f'CNS{w}', 'amb'], lo[f'CYD{w}', 'amb'] = 2.0, -1.0, 0.0
            for c in (f'CYS{w}', f'CNS{w}', f'CYD{w}'):
                particle[c] = -5.0
        for c in ('LsS1', 'LsD1', 'RsS1', 'RsD1'):
            lo[c, 'same'], lo[c, 'diff'] = 3.0, -2.0
        lo['RsS1', 'diff'] = 0.5                      # ordered, but the wrong sign
        q = analyze_status.item_quantities({'lo': lo, 'noun': dict(lo), 'particle': particle})
        self.assertAlmostEqual(q['spec_s'], 0.6)
        self.assertAlmostEqual(q['spec_l'], 0.8)
        self.assertAlmostEqual(q['spec'], 0.7)
        self.assertAlmostEqual(q['decay_R'], 0.3)
        self.assertAlmostEqual(q['content'], 3.0)
        self.assertAlmostEqual(q['form_vs_content'], -1.0)
        self.assertAlmostEqual(q['check_s'], 3.0)
        self.assertAlmostEqual(q['check_closed'], 4.0)
        self.assertTrue(q['controls_ordered'])
        self.assertEqual((q['diff_wrong_sign'], q['same_wrong_sign']), (1, 0))


class StatusAnalysis(unittest.TestCase):
    """Statistical categories, equivalence test and admission of the question-status design."""

    def test_primary_tests_share_one_holm_family(self):
        import analyze_status
        # Under separate adjustments, the smallest p of each kind would pass (3 * 0.01).
        configs = {k: {'summary': {'spec': {'p_t': diff}}, 'tost_p': tost}
                   for k, diff, tost in [('a', 0.010, 0.2), ('b', 0.03, 0.011), ('c', 0.5, 0.001)]}
        adjusted = analyze_status.primary_holm(configs, list(configs))
        self.assertEqual(len(adjusted), 6)
        self.assertAlmostEqual(adjusted['c', 'tost'], 0.006)
        self.assertAlmostEqual(adjusted['a', 'difference'], 0.050)
        self.assertAlmostEqual(adjusted['b', 'tost'], 0.050)
        self.assertAlmostEqual(adjusted['b', 'difference'], 0.090)

    def test_bounds_are_half_the_first_study_contrast_capped(self):
        import json
        import analyze_status
        stored = json.loads((analyze.STUDY / 'results' / 'confirm.json').read_text())['configurations']
        for key, entry in stored.items():
            self.assertAlmostEqual(analyze_status.bound(key), min(0.4, entry['all']['d_qud']['mean'] / 2))
        self.assertEqual([round(analyze_status.bound(m + '/raw'), 2) for m in ('llama3', 'qwen2.5', 'gemma3')],
                         [0.40, 0.20, 0.23])

    def test_tost_p_tests_the_stated_hypotheses(self):
        import numpy as np
        from scipy import stats
        import analyze_status
        x = [0.05, -0.03, 0.02, 0.00, -0.04, 0.03, 0.01, -0.02]
        n, mean = len(x), float(np.mean(x))
        se = float(np.std(x, ddof=1)) / n ** 0.5
        # The larger of the two one-sided p values, against -limit and +limit.
        expected = max(stats.t.sf((mean + 0.2) / se, n - 1), stats.t.cdf((mean - 0.2) / se, n - 1))
        self.assertAlmostEqual(analyze_status.tost_p(x, 0.2), expected)
        self.assertLess(analyze_status.tost_p(x, 0.2), 0.001)
        # p < alpha exactly when the (1 - 2 alpha) interval lies strictly inside the bound.
        for limit in (0.01, 0.02, 0.03, 0.05, 0.2):
            half = stats.t.ppf(0.95, n - 1) * se
            self.assertEqual(analyze_status.tost_p(x, limit) < 0.05, -limit < mean - half and mean + half < limit)
        # Boundary: a mean sitting on the bound gives a one-sided p of one half.
        shifted = [v - mean + 0.2 for v in x]
        self.assertAlmostEqual(analyze_status.tost_p(shifted, 0.2), 0.5)
        # A zero-width bound can never be met; a mean outside the bound cannot pass.
        self.assertGreaterEqual(analyze_status.tost_p(x, 0.0), 0.5)
        self.assertGreater(analyze_status.tost_p([v + 1 for v in x], 0.2), 0.99)
        self.assertEqual(analyze_status.tost_p([0.1], 0.2), 1.0)

    def test_category_uses_only_the_two_adjusted_p_values(self):
        import analyze_status
        category = analyze_status.category
        self.assertEqual(category(0.5, 0.001, 0.9), 'R+')
        self.assertEqual(category(-0.5, 0.001, 0.9), 'R-')
        self.assertEqual(category(0.01, 0.9, 0.001), 'E')
        self.assertEqual(category(0.01, 0.9, 0.2), 'U')          # an interval containing zero is not equivalence
        self.assertEqual(category(0.05, 0.001, 0.001), 'R+')      # rejected and inside the bound: still R
        self.assertEqual(category(0.5, 0.05, 0.05), 'U')          # the thresholds are strict

    def test_a_removed_live_contrast_is_classified_not_gated(self):
        """A live question that removes the contrast is R-, whatever the sign of the live contrast."""
        import analyze_status
        lo, particle = {}, {}
        for kind, effect in {'Ls': 0.1, 'Rs': 0.5, 'Ll': 0.1, 'Rl': 0.5}.items():
            for w in '12':
                lo[f'{kind}S{w}', 'amb'], lo[f'{kind}D{w}', 'amb'] = effect, 0.0
        q = analyze_status.item_quantities({'lo': lo, 'noun': dict(lo), 'particle': particle})
        self.assertAlmostEqual(q['spec'], -0.4)
        self.assertAlmostEqual(q['het'], 0.0)
        self.assertEqual(analyze_status.category(q['spec'], 0.001, 0.9), 'R-')

    def test_pooled_estimand_is_one_balanced_contrast(self):
        import analyze_status
        import random
        rng = random.Random(1)
        lo = {(f'{status}{lag}{form}{w}', 'amb'): rng.uniform(-3, 3)
              for status in 'LR' for lag in 'sl' for form in 'SD' for w in '12'}
        q = analyze_status.item_quantities({'lo': lo, 'noun': dict(lo), 'particle': {}})
        weight = {('L', 'S'): 0.25, ('R', 'D'): 0.25, ('L', 'D'): -0.25, ('R', 'S'): -0.25}
        expected = sum(weight[c[0], c[2]] * value for (c, _), value in lo.items())
        self.assertAlmostEqual(q['spec'], expected)
        self.assertAlmostEqual(q['spec'], (q['spec_s'] + q['spec_l']) / 2)
        self.assertAlmostEqual(q['het'], q['spec_s'] - q['spec_l'])
        del lo['LsS1', 'amb']                                      # a missing cell drops the item
        self.assertIsNone(analyze_status.item_quantities({'lo': lo, 'noun': dict(lo), 'particle': {}})['spec'])

    def test_form_checks_and_matched_controls(self):
        import analyze_status
        lo, particle = {}, {}
        for kind in ('Ls', 'Rs', 'Ll', 'Rl'):
            for w in '12':
                lo[f'{kind}S{w}', 'amb'], lo[f'{kind}D{w}', 'amb'] = 1.0, 0.0
                particle[f'{kind}S{w}'] = -1.0 if kind[0] == 'L' else -4.0
                particle[f'{kind}D{w}'] = -1.0 if kind[0] == 'L' else -1.5     # weak manipulation for D questions
        for c, same, diff in (('LsS1', 4.0, -2.0), ('LsD1', 3.0, -2.0), ('RsS1', 3.5, -2.0), ('RsD1', 3.0, -2.5)):
            lo[c, 'same'], lo[c, 'diff'] = same, diff
        q = analyze_status.item_quantities({'lo': lo, 'noun': dict(lo), 'particle': particle})
        self.assertAlmostEqual(q['check_sS'], 3.0)
        self.assertAlmostEqual(q['check_sD'], 0.5)
        self.assertAlmostEqual(q['check_s'], 1.75)       # F2 uses this pooled value; the by-form split is a diagnostic
        self.assertAlmostEqual(q['matched_same'], (4.0 - 3.0) - (3.5 - 3.0))
        self.assertAlmostEqual(q['matched_diff'], (-2.0 + 2.0) - (-2.0 + 2.5))
        other = dict(q, check_sD=0.7, check_sS=2.5, check_lS=3.2, check_lD=0.4)
        diagnostic = analyze_status.by_form_diagnostic({'a': q, 'b': other})
        self.assertTrue(diagnostic['check_sD']['flag'])
        self.assertEqual(diagnostic['check_sD']['items_at_least_1'], 0)


class StatusSampleSize(unittest.TestCase):
    """The sample-size rule: its two probabilities and its decision."""

    ALPHA = 0.05 / 6

    def test_power_is_the_size_of_the_test_at_zero_and_grows_to_one(self):
        import simulate
        for n in (120, 160, 200):
            self.assertAlmostEqual(simulate.power_at(0.0, 0.7, n, self.ALPHA), self.ALPHA, places=10)
            self.assertAlmostEqual(simulate.power_at(0.0, 0.7, n, 0.05), 0.05, places=10)
        self.assertGreater(simulate.power_at(5.0, 0.7, 120, self.ALPHA), 0.999999)
        self.assertLess(simulate.power_at(0.2, 0.7, 120, self.ALPHA), simulate.power_at(0.2, 0.7, 160, self.ALPHA))
        self.assertLess(simulate.power_at(0.2, 0.9, 120, self.ALPHA), simulate.power_at(0.2, 0.7, 120, self.ALPHA))
        self.assertAlmostEqual(simulate.power_at(-0.2, 0.7, 120, self.ALPHA),
                               simulate.power_at(0.2, 0.7, 120, self.ALPHA), places=12)   # two-sided

    def test_noncentral_t_power_matches_a_direct_simulation_of_the_test(self):
        import numpy as np
        from scipy import stats
        import simulate
        effect, sd, n = 0.2, 0.7, 120
        x = np.random.default_rng(7).normal(effect, sd, size=(40_000, n))
        t = x.mean(axis=1) / (x.std(axis=1, ddof=1) / np.sqrt(n))
        simulated = float((np.abs(t) > stats.t.ppf(1 - self.ALPHA / 2, n - 1)).mean())
        self.assertAlmostEqual(simulate.power_at(effect, sd, n, self.ALPHA), simulated, delta=0.01)

    def test_tost_simulation_matches_exact_integration(self):
        import simulate
        for limit, sd, n in ((0.2, 0.63, 120), (0.23, 0.79, 160), (0.4, 0.64, 120), (0.2, 0.9, 200), (0.2, 1.5, 120)):
            exact = simulate.tost_probability_exact(limit, sd, n, self.ALPHA)
            simulated = simulate.tost_probability(limit, sd, n, self.ALPHA, [1, n])
            self.assertAlmostEqual(simulated, exact, delta=0.012)       # > 3 Monte Carlo standard errors

    def test_tost_simulation_agrees_with_the_analysis_p_value(self):
        import numpy as np
        import analyze_status
        import simulate
        limit, sd, n, draws = 0.2, 0.7, 120, 400
        passed = simulate.tost_probability(limit, sd, n, self.ALPHA, 11, draws=draws)
        x = np.random.default_rng(11).normal(0.0, sd, size=(draws, n))
        by_p_value = sum(analyze_status.tost_p(list(row), limit) < self.ALPHA for row in x) / draws
        self.assertAlmostEqual(passed, by_p_value)

    def test_tost_boundary_cases(self):
        import simulate
        # Size: with the true mean on the bound, the test passes with probability alpha at most.
        on_bound = simulate.tost_probability(0.2, 0.3, 200, self.ALPHA, 3, true_mean=0.2)
        self.assertAlmostEqual(on_bound, self.ALPHA, delta=0.004)
        self.assertAlmostEqual(simulate.tost_probability_exact(0.2, 0.3, 200, self.ALPHA, true_mean=0.2),
                               self.ALPHA, delta=1e-4)
        self.assertLess(simulate.tost_probability_exact(0.2, 0.3, 200, self.ALPHA, true_mean=0.3), 1e-6)
        # A bound of zero, or one far below the standard error, can never be met.
        self.assertEqual(simulate.tost_probability(0.0, 0.7, 120, self.ALPHA, 3), 0.0)
        self.assertEqual(simulate.tost_probability(0.01, 5.0, 120, self.ALPHA, 3), 0.0)
        self.assertLess(simulate.tost_probability_exact(0.01, 5.0, 120, self.ALPHA), 1e-9)
        # A bound many standard errors wide is always met.
        self.assertEqual(simulate.tost_probability(5.0, 0.7, 120, self.ALPHA, 3), 1.0)
        self.assertAlmostEqual(simulate.tost_probability_exact(5.0, 0.7, 120, self.ALPHA), 1.0, places=9)
        # Deterministic for a given seed; different seeds differ only by Monte Carlo error.
        a = simulate.tost_probability(0.2, 0.7, 120, self.ALPHA, [20261117, 0, 120])
        self.assertEqual(a, simulate.tost_probability(0.2, 0.7, 120, self.ALPHA, [20261117, 0, 120]))
        self.assertAlmostEqual(a, simulate.tost_probability(0.2, 0.7, 120, self.ALPHA, [20261117, 1, 120]), delta=0.02)

    def test_upper_bound_of_the_standard_deviation(self):
        import simulate
        from scipy import stats
        for n in (8, 120):
            factor = simulate.sd_upper(1.0, n)
            # Definition: the true SD lies below the bound with probability 0.80.
            self.assertAlmostEqual(stats.chi2.sf((n - 1) / factor ** 2, n - 1), 0.80, places=9)
        self.assertAlmostEqual(simulate.sd_upper(1.0, 120), 1.060, places=3)
        self.assertAlmostEqual(simulate.sd_upper(1.0, 8), 1.353, places=3)
        self.assertGreater(simulate.sd_upper(1.0, 8), simulate.sd_upper(1.0, 120))
        self.assertAlmostEqual(simulate.sd_upper(2.0, 120), 2 * simulate.sd_upper(1.0, 120))

    def test_decision_rule(self):
        import simulate

        def models(sd):
            return {m: {'sd': sd, 'n': 120, 'bound': 0.2} for m in ('a', 'b', 'c')}
        small, medium, large = (simulate.status_sample_size(models(sd)) for sd in (0.40, 0.58, 1.20))
        self.assertEqual((small['N'], small['shortfalls']), (120, []))
        self.assertEqual((medium['N'], medium['shortfalls']), (160, []))
        self.assertEqual(large['N'], 200)
        self.assertEqual(len(large['shortfalls']), 6)              # three models, both criteria
        # The worst model decides: one noisy model moves N for all.
        mixed = models(0.40)
        mixed['b']['sd'] = 0.58
        self.assertEqual(simulate.status_sample_size(mixed)['N'], 160)
        # Both criteria are required, and the result is reproducible.
        row = medium['models']['a']['candidates'][0]
        self.assertGreaterEqual(row['power'], 0.80)
        self.assertLess(row['equivalence'], 0.80)
        self.assertEqual(simulate.status_sample_size(models(0.58)), medium)
        self.assertEqual(medium['alpha'], self.ALPHA)
        # Only standard deviations, item counts and bounds enter the rule.
        self.assertEqual(set(models(1.0)['a']), {'sd', 'n', 'bound'})

    def test_holm_is_never_more_conservative_than_bonferroni(self):
        """Planning at alpha / 6 is a lower bound on what the joint Holm analysis rejects."""
        import random
        rng = random.Random(5)
        for _ in range(500):
            p = {k: rng.random() ** 3 for k in 'abcdef'}
            adjusted = analyze.holm(p)
            for k in p:
                self.assertLessEqual(adjusted[k], min(1.0, 6 * p[k]) + 1e-15)
                if p[k] < self.ALPHA:
                    self.assertLess(adjusted[k], 0.05)

    def test_f2_checkpoint_removes_one_model_and_stops_for_two(self):
        import analyze_status
        import simulate
        configs = {key: {'n_items': 120, 'admission': {'F2_manipulation': True}}
                   for key in analyze_status.EXPLORATORY_CONFIGS}
        stored = {'run': analyze_status.EXPLORATORY_RUN, 'stage': 'exploratory', 'configurations': configs}
        configs['gemma3/raw']['admission']['F2_manipulation'] = False
        for key in ('llama3/raw', 'qwen2.5/raw'):
            configs[key]['summary'] = {'spec': {'n': 120, 'sd': 0.4}}
        go = simulate.status_checkpoint(stored)
        self.assertEqual((go['decision'], go['F2_failed'], go['alpha']), ('go', ['gemma3/raw'], self.ALPHA))
        self.assertEqual(set(go['models']), {'llama3', 'qwen2.5'})
        configs['qwen2.5/raw']['admission']['F2_manipulation'] = False
        stop = simulate.status_checkpoint(stored)
        self.assertEqual((stop['decision'], stop['F2_failed'], stop['N']),
                         ('stop', ['gemma3/raw', 'qwen2.5/raw'], None))


if __name__ == '__main__':
    unittest.main()
