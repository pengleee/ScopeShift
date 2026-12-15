"""B3 analysis path on synthetic records (the real records need the author's machine).

    python -m unittest discover -s analysis/exploratory/tests
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import b3_surprisal as b3  # noqa: E402
from common import load_run, sha256_file  # noqa: E402


class AnalyzeSyntheticRecords(unittest.TestCase):
    def test_known_linear_relation_is_recovered(self):
        # Synthetic target log-probabilities with Delta_surp(i) = 0.5 * Delta_Q(i) - 0.2 exactly, so the
        # Spearman correlation is 1, gamma = 2, alpha = 0.4 and the intercept change is 0.4 - 2 * mean.
        exp1 = load_run('confirm')[('llama3', 'raw')]
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            lines = []
            for trial in b3.plan():
                cells = exp1[trial['item_id']]
                dq = np.mean([cells[(s, 'amb')]['log_odds_sg'] - cells[(d, 'amb')]['log_odds_sg']
                              for s, d in b3.PAIRS])
                # -logp(S) + logp(D) = 0.5 dq - 0.2 when logp(D) = -10 and logp(S) = -10 - (0.5 dq - 0.2)
                value = -10.0 if trial['context'] in ('N', 'D1', 'D2') else -10.0 - (0.5 * dq - 0.2)
                lines.append(json.dumps({'item_id': trial['item_id'], 'context': trial['context'], 'status': 'ok',
                                         'target': {'logprob': value}}))
            (data / 'llama3-raw.jsonl').write_text('\n'.join(lines) + '\n')
            manifest = {'runs': [{'model': 'llama3', 'records': 'llama3-raw.jsonl',
                                  'records_sha256': sha256_file(data / 'llama3-raw.jsonl')}]}
            (data / 'manifest.json').write_text(json.dumps(manifest))
            rows, items = b3.analyze_records(data)
        row = rows[0]
        self.assertEqual(row['n'], 120)
        self.assertAlmostEqual(row['spearman_rho'], 1.0, places=12)
        self.assertAlmostEqual(row['gamma'], 2.0, places=9)
        self.assertAlmostEqual(row['alpha'], 0.4, places=9)
        self.assertAlmostEqual(row['intercept_change'], 0.4 - row['dq_mean'], places=9)

    def test_no_records_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(b3.analyze_records(Path(tmp)))

    def test_plan_matches_the_frozen_confirmation_prompts(self):
        summary = b3.check_plan(b3.plan())
        self.assertEqual(summary['trials'], 600)
        self.assertTrue(summary['matches_confirm_prompts'])


if __name__ == '__main__':
    unittest.main()
