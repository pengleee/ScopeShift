# ScopeShift

Code, item tables, raw model records and analysis results for the paper

> **Preceding Questions Shift Continuation Preferences after Scope-Ambiguous
> Sentences in Language Models**

The study presents *Every kid climbed a tree* as a reply to different
questions and measures, from each model's next-token probabilities, whether
the following sentence is expected to mention *the tree* or *the trees*.

| Path | Content |
|---|---|
| `study/materials/` | Experiment 1: 8 development and 120 confirmation frames (`items.csv`); Experiment 2: 200 frames (`status_confirm.csv`) and the checklist decision for each (`status_confirm_review.csv`) |
| `study/src/` | Prompt builder, offline scorer, trial runner, analysis, precision simulation, semantic check, and `report.py`, which writes the paper's numbers, tables and figures |
| `study/data/` | Raw records, one directory per run, with manifests and SHA-256 hashes (see *Runs* below) |
| `study/results/` | Analysis outputs regenerated from the raw records |
| `study/tests/` | Test suite |
| `analysis/exploratory/` | The exploratory analyses reported in the paper's appendix: code, tests and outputs |
| `tools/` | Reproduction script for the main analyses and the pinned Python versions |
| `MODELS.md` | Model weights, quantization and scoring-server builds |

## Runs

| Directory | Experiment | Role |
|---|---|---|
| `pilot` | 1 | Development pilot and admission checks (items D01–D08) |
| `confirm` | 1 | **Confirmatory** run, items C01–C120 |
| `confirm_cpu` | 1 | Planned robustness rerun of `confirm` on the CPU back end |
| `order_check` | 1 | Post hoc check of trial-order dependence (3 items) |
| `status_pilot` | 2 | Pilot on the development items |
| `status_dev120` | 2 | Development run on the Experiment 1 confirmation items |
| `status_dev120_replay` | 2 | Rerun of `status_dev120` with the same trial sequence; its record files are byte-identical to those of `status_dev120` |
| `status_confirm` | 2 | **Confirmatory** run, items C201–C400 |

Each run's `manifest.json` records its design and the SHA-256 of every record
file, the item table, the model weights and the server binary. The two
`status_dev120` runs also keep an `environment.json` with the machine and
software versions at run time. Local paths and the commit and branch names of
the private development repository were removed from these records and from
the `status_confirm` manifest; no file covered by a hash was changed.

The `pilot` manifest records the hash of an earlier version of `items.csv`.
The development items D01–D08, the only items the pilot scored, are unchanged
in the current file; the prompts stored in the pilot records show their wording.

## Experiment 2 item checklist

Each Experiment 2 frame was checked against these criteria before any of them
was scored; `study/materials/status_confirm_review.csv` gives the decision for
each item (194 accepted, 6 revised). The six revised frames were checked again
after revision and accepted; the table records the first-round decision.

- **A.** The target *Every [subject] [past verb] [article] [object].* and the four question frames read as natural English, with correct verb forms, article and object plural.
- **B.** In the stated setting, several agents can act on one token (together or in sequence), and each agent can act on a separate token.
- **C.** The setting does not name the object and does not presuppose shared or separate objects.
- **N.** The neutral prompt *What happened [setting]?* is grammatical. Every item uses this prompt as its baseline.

## Reproduce

Analysis from the stored raw records (Python 3.12; no model or GPU needed):

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r tools/requirements-analysis.txt   # NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.9.2
python3 -m unittest discover -s study/tests
sh tools/reproduce.sh                  # Experiments 1 and 2
sh analysis/exploratory/run_all.sh     # exploratory analyses (paper appendix)
```

Together the two scripts regenerate every number, table and figure in the
paper.

`reproduce.sh` copies the tracked files to a scratch directory, so the
checkout is not changed. There it verifies the record hashes, reruns the
analysis of every run from its raw records and compares the results with the
committed ones: they must agree value by value up to floating-point rounding
(1e-12). It also regenerates the paper's numbers, tables and figures and
prints where they are.

To write the paper's numbers, tables and figures into `manuscript/generated/`
of the checkout, run `python3 study/src/report.py` from the repository root
(the root `matplotlibrc` sets the figure font type). The manuscript itself is
not part of this repository.

`python3 study/src/analyze.py confirm --check` compares the JSON text exactly.
On a platform other than the author's Mac it can fail on the last digit of a
few p-values (differences of at most 1e-15) even with the pinned versions;
`reproduce.sh` and `study/src/check_results.py` report these as rounding.

`run_all.sh` recomputes the exploratory analyses from the same raw records,
writes the results to `analysis/exploratory/out/` in the checkout and then runs
the exploratory unit tests; `git diff` shows any change. With the pinned
versions on another platform, the last digits of a few values in
`b2.json` and `b2_fits.csv` can differ.

The GitHub Actions workflow *Reproduce* (started by hand) runs both unit-test
suites, `study/src/check_results.py` and `tools/reproduce.sh`. It does not run
`run_all.sh`.

### Model inference

macOS with the Ollama app, which bundles `llama-server`, and the models
`llama3:latest`, `qwen2.5:7b-instruct-q4_K_M` and `gemma3:12b` pulled:

```sh
python3 study/src/run.py --split conf --run confirm_rerun
```

The scorer runs the native arm64 server with GPU offload (`--gpu-layers 0`
selects the CPU back end). A fixed trial sequence on one back end reproduces
byte for byte; across back ends item-level values differ slightly. The model
weights are not redistributed.

## Citation

See `CITATION.cff`.

## License

Code (all `*.py` and `*.sh` files) is under the MIT License (`LICENSE`). Item
tables, raw records, results and the documentation are under CC BY 4.0
(`LICENSE-data`). The raw records contain model outputs; records produced
with Llama 3 may be subject to the Meta Llama 3 Community License, including
its restriction on using model outputs to improve other large language models.
