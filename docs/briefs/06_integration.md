# Brief 06: Integration, tests, plan and midpoint report

Owner: both (Al-Zayed Al-Hassan aa13489, Sharvin Gavad sg9469).

## Existing status (2026-10-26)

- Repo scaffold exists; `common/` (metrics, seeding, synthetic Carinthia) is frozen and tested.
- Workstreams 1 to 5 are landing their packages concurrently. Nothing has been trained; no GPU run has
  happened; no data has been downloaded.
- Integration files created today: `docs/PLAN.md`, `docs/midpoint_report_template.md`,
  `scripts/make_midpoint_pdf.py`, `Makefile`, `tests/test_integration_contracts.py`, `docs/briefs/README.md`,
  this brief, `results/README.md`.
- The template renders to exactly 2 pages with every numeric cell reading "TBD, run pending".

## Dependencies

| Needs | From | Why |
| --- | --- | --- |
| `semdefect.data.make_splits(csv_path, seed, out_json=...)` writing `{train, val, test, seed, policy}` | Workstream 1 | Contract test (c) and `make splits` |
| `semdefect.distill.build_student(name, num_classes, pretrained)` returning `[B,3,H,W] -> [B,6]` | Workstream 3 | Contract test (d) |
| `scripts/slurm/*.sbatch` with account `ece_gy_9143_b-2026fa`, `set -euo pipefail`, no self-submission | Workstreams 2 to 5 | Contract test (e) |
| `results/<run>/metrics.json` with `macro_f1`, `per_class`, and a four-class macro-F1 field | Workstreams 2 to 4 | Midpoint results table |
| `results/<run>/bench.csv` with the columns in `docs/BENCH_PROTOCOL.md` | Workstream 5 | Midpoint results table (images/sec, peak memory, p99) |
| `scripts/verify_dataset.py --csv <path>` | Workstream 1 | `make verify-data` |
| `reportlab` (installed locally; add to a dev extra if the lead agrees) | pyproject | `make midpoint-pdf` |

Interface changes go through `docs/INTERFACE_REQUESTS.md`; this workstream resolves them and does not
edit other workstreams' module internals.

## Outputs

| Path | Purpose |
| --- | --- |
| `docs/PLAN.md` | Milestone table with status, path to the Nov 13 midpoint, decisions, risks and fallbacks, per-person contribution ledger |
| `docs/midpoint_report_template.md` | 2-page-shaped checkpoint with the five required sections and honesty rules in HTML comments |
| `scripts/make_midpoint_pdf.py` | Renders the Markdown to a Times-Roman PDF (0.8 inch margins, 10.5 pt body) and refuses more than 2 pages |
| `Makefile` | `test`, `test-fast`, `lint`, `splits`, `verify-data`, `midpoint-pdf`, `help` |
| `tests/test_integration_contracts.py` | Enforces the CONVENTIONS contracts; skips what has not landed, never fails on absence |
| `docs/briefs/README.md` | Brief index and ownership map |
| `results/README.md` | Per-run layout and git-ignore policy |

## Acceptance tests

1. `make test` passes on a CPU box with no network and no real data (skips allowed, failures not).
2. `python3 -m pytest tests/test_integration_contracts.py` passes with every package landed; today it
   passes with 12 tests.
3. `make midpoint-pdf` on the unfilled template produces a 2-page PDF; on a 3-page input it exits non-zero
   with a message naming the page count and the limit.
4. `make splits` and `make verify-data` print a clear message (and exit non-zero) when `data/carinthia.csv`
   is absent, instead of a traceback.
5. No file under `src/`, `docs/`, `tests/` contains an em dash (enforced by contract test (f)).
6. Every "Done" row in `docs/PLAN.md` points at a path that exists in the repo.

## Midpoint deliverable

The filled 2-page PDF, rendered by `scripts/make_midpoint_pdf.py` from `docs/midpoint_report_template.md`
after it has been filled from real, committed results files (`results/<run>/metrics.json`,
`results/<run>/bench.csv`). Due November 13, 2026, 11:59 PM on Brightspace, worth 3% of the grade. The final
presentation must corroborate it.

Process:

1. Nov 10: results freeze. Anything without a committed results file goes under "Remaining bottlenecks".
2. Nov 10 to 12: fill the template; run `make midpoint-pdf`; both teammates review the PDF against the
   honesty rules at the top of the template.
3. Nov 12 or 13: one teammate uploads the PDF to Brightspace. The PDF is NOT submitted by any agent or
   automated environment.

## Open items

- `reportlab` is not in `pyproject.toml`; needs a one-line note in `docs/INTERFACE_REQUESTS.md` if the lead
  wants it in the `dev` extra.
- Briefs 01 to 05 are written by their owners.
