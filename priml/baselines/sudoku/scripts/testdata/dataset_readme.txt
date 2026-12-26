# sudoku-hard-catalogs

Five public hardest-sudoku catalogs assembled into one evaluation
dataset with per-row provenance.

Rows: 3 unique puzzles. Built (UTC): <today>.

## Schema

`test.csv` uses the `sapientinc/sudoku-extreme` evaluation-CSV schema
plus two provenance columns:

| column | meaning |
|---|---|
| `source` | upstream file id (tdoku archive member basename, or |
| | `named_hardest` for the inline celebrity set) |
| `question` | 81 chars, `.` = blank, `1`-`9` = givens |
| `answer` | 81 digits, the puzzle's unique solution |
| `rating` | `0` placeholder -- the sudoku-extreme difficulty |
| | rating is not reproduced here; do not compare |
| `source_name` | catalog id (see table below) |
| `source_url` | public URL the catalog came from |

Duplicate puzzles across catalogs keep ONE row and semicolon-join
`source`, `source_name`, and `source_url` (URLs deduplicated, order
preserved). Row order: catalog priority order below, source order
within each catalog.

The `test/` and `train/` directories hold the same rows in the npy
training layout (uint8 `[N, 81]` tokens: 1 blank, 2-10 digits, vocab
11); `train/` is a single-row stub (this is an evaluation-only
dataset). `manifest.json` pins per-file sha256 digests.

## Catalogs

| source_name | puzzles | new | dup | fetched from |
|---|---|---|---|---|
| named_hardest | 2 | 2 | 0 | per-row URLs |
| royle17 | 2 | 1 | 1 | https://github.com/t-dillon/tdoku/raw/a05701253ed175e2859063dec3cf01a7f5b9c6a7/data.zip |

- `named_hardest`: AI Escargot (Inkala 2006), Inkala 2010, Inkala
  2012, Golden Nugget; each row's `source_url` is its own canonical
  page (sudokuwiki.org, norvig.com, sudokusnake.com).
- `magictour1465`: the magictour top1465 hardest list, via the
  tdoku data archive member `data/puzzles3_magictour_top1465`.
- `backtrack_hardest`: the enjoysudoku-forum HardestDatabase110626
  list (hardest for classical backtracking), member
  `data/puzzles6_forum_hardest_1106`.
- `se11plus`: every public puzzle rated SE >= 11.0 (1905 list),
  member `data/puzzles5_forum_hardest_1905_11+`.
- `royle17`: Gordon Royle's completed 17-clue collection (CC-BY-2.5
  per the collection's mirrors), member `data/puzzles2_17_clue`.

The tdoku data archive (BSD-2-Clause, github.com/t-dillon/tdoku) is
digest-pinned: sha256 `9be0601c721ac4e702e3fe097576f025fcb99b216aabfe9dbea37cac43e6bc4f`.

## Duplicates

1 cross-catalog exact-duplicate rows were
merged (kept-catalog + duplicate-catalog histogram):

- `named_hardest+royle17`: 1

## Overlap with sudoku-extreme

Two joins against the `sapientinc/sudoku-extreme` train/test
splits. `exact` hash-joins canonical question strings (literal row
sharing). `derived` counts extreme rows whose `source` tag names
the catalog: extreme stores validity-preserving shuffles of its
source rows, so exact overlap can be 0 while a whole catalog is
present as transformed variants.

| source_name | total | exact train | exact test | exact neither | derived train | derived test |
|---|---|---|---|---|---|---|
| named_hardest | 2 | 0 | 1 | 1 | 0 | 0 |
| royle17 | 2 | 1 | 0 | 1 | 1 | 2 |

## Labels

Every `answer` is the puzzle's unique solution, derived by classical
code as data preparation only (never part of any evaluation path):
an exhaustive enumerator certifies each row has exactly one
completion, and an independent completion validator re-checks it.
