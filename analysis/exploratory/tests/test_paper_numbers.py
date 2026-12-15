"""The paper cites exploratory numbers only as \\X{key}, and every key comes from the csv files.

    python -m unittest discover -s analysis/exploratory/tests
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import make_tex  # noqa: E402

PAPER = HERE.parents[1] / 'manuscript'


@unittest.skipUnless((PAPER / 'main.tex').exists(), 'manuscript not in this repository')
class PaperNumbers(unittest.TestCase):
    def test_numbers_file_matches_the_csv_files(self):
        self.assertEqual((HERE / 'out' / 'numbers.tex').read_text(), make_tex.render())

    def test_every_cited_key_is_defined(self):
        defined = set(re.findall(r'exp@([^\\]+)\\endcsname', (HERE / 'out' / 'numbers.tex').read_text()))
        cited = set()
        for path in sorted(p for p in PAPER.rglob('*.tex') if p.relative_to(PAPER).parts[0] not in ('generated', 'styles', 'build')):
            cited |= set(re.findall(r'\\X\{([^}]+)\}', path.read_text()))
        self.assertTrue(cited)
        self.assertFalse(sorted(cited - defined), 'cited in the paper but not generated')

    def test_paper_reads_the_generated_file(self):
        self.assertIn('\\input{../analysis/exploratory/out/numbers}', (PAPER / 'main.tex').read_text())


if __name__ == '__main__':
    unittest.main()
