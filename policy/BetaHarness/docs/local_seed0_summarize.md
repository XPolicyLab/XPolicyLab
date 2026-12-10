# Local RoboDojo results (seed 0)

Historical self-evaluation of the frozen BetaHarness source `57dbfb4baa31b1cdd95151f42f81d1758dff3898`. The original batch and sequential backfill supply 50 valid episodes for each of the 34 non-Open base tasks. These are local measurements, not official leaderboard scores or a simulator evaluation of BetaHarness 0.2.1rc7. The historical adapter used the earlier active-finish hook.

## Dimension summary

Each task averages its native scores (0 to 100) and binary success outcomes over valid episodes, including applicable random variants. Tasks have equal weight within each dimension. Each of the four dimensions has equal weight in the overall result.

| Dimension | Tasks | Valid | Successes | SR | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| generalization | 12 | 600 | 447 | 74.50% | 78.87 |
| precision | 8 | 400 | 302 | 75.50% | 79.46 |
| long-horizon | 8 | 400 | 293 | 73.25% | 80.68 |
| memory | 6 | 300 | 276 | 92.00% | 92.17 |
| **Overall** | **34** | **1,700** | **1,318** | **78.81%** | **82.79** |

## Per-task results

| Dimension | Base task | Valid | Successes | SR | Score |
| --- | --- | ---: | ---: | ---: | ---: |
| generalization | `arrange_largest_number` | 50 | 49 | 98.00% | 98.30 |
| generalization | `fold_clothes` | 50 | 40 | 80.00% | 83.20 |
| generalization | `hang_mugs` | 50 | 24 | 48.00% | 64.70 |
| generalization | `make_toast` | 50 | 41 | 82.00% | 83.00 |
| generalization | `pack_objects_into_box` | 50 | 36 | 72.00% | 84.20 |
| generalization | `pour_liquid_into_cup` | 50 | 18 | 36.00% | 36.00 |
| generalization | `push_T` | 50 | 47 | 94.00% | 94.00 |
| generalization | `sort_nesting_dolls_by_size` | 50 | 45 | 90.00% | 90.00 |
| generalization | `stack_blocks` | 50 | 50 | 100.00% | 100.00 |
| generalization | `stack_bowls` | 50 | 48 | 96.00% | 96.60 |
| generalization | `store_laptop_and_headphones` | 50 | 3 | 6.00% | 24.40 |
| generalization | `sweep_blocks` | 50 | 46 | 92.00% | 92.00 |
| precision | `build_tower` | 50 | 39 | 78.00% | 82.00 |
| precision | `deposit_coin` | 50 | 30 | 60.00% | 67.60 |
| precision | `fasten_screws` | 50 | 49 | 98.00% | 99.00 |
| precision | `insert_key` | 50 | 5 | 10.00% | 23.50 |
| precision | `insert_tubes` | 50 | 43 | 86.00% | 91.60 |
| precision | `play_Xylophone` | 50 | 46 | 92.00% | 92.00 |
| precision | `plug_in_charger` | 50 | 45 | 90.00% | 90.00 |
| precision | `pour_balls_into_vase` | 50 | 45 | 90.00% | 90.00 |
| long-horizon | `classify_objects` | 50 | 49 | 98.00% | 98.80 |
| long-horizon | `fill_egg_holder` | 50 | 0 | 0.00% | 16.80 |
| long-horizon | `fill_pen_holder` | 50 | 39 | 78.00% | 87.80 |
| long-horizon | `make_kong` | 50 | 29 | 58.00% | 58.00 |
| long-horizon | `organize_table` | 50 | 36 | 72.00% | 93.00 |
| long-horizon | `play_stacking_toy` | 50 | 44 | 88.00% | 95.20 |
| long-horizon | `play_tic_tac_toe` | 50 | 47 | 94.00% | 97.00 |
| long-horizon | `put_bottles_into_dustbin` | 50 | 49 | 98.00% | 98.80 |
| memory | `cover_blocks` | 50 | 50 | 100.00% | 100.00 |
| memory | `imitate_sorting_sequence` | 50 | 49 | 98.00% | 99.00 |
| memory | `match_and_pick_from_conveyor` | 50 | 48 | 96.00% | 96.00 |
| memory | `press_by_number` | 50 | 33 | 66.00% | 66.00 |
| memory | `swap_T` | 50 | 48 | 96.00% | 96.00 |
| memory | `swap_blocks` | 50 | 48 | 96.00% | 96.00 |

The 1,700 scored episodes include 382 failures. Counts exclude simulator-declared unstable layouts. Sequential backfill supplied 14 valid episodes across three tasks (seven successes and seven failures). See the [development log](development_log.md) for collection details.

Source file checksums (SHA-256):

- `final-1700-valid.json` = `3000e10e97410734a9507f20c46fdd378432fc89d0910de17fec5f467f35c695`
- `final-summary.json` = `9fb57a4950bdcd0b68d4192caceb1d81c1a8f84aec60f699e2538d0da288ef22`
