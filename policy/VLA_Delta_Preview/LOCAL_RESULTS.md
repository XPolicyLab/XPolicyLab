# VLA-Delta-0.5-Preview-Robodojo local simulation results

RoboDojo revision `d419d61`, Dual ARX5, end-effector control, 15 actions per prediction.

## Scores

We evaluated **VLA-Delta-0.5-Preview** locally on 42 RoboDojo tasks across 54 configurations with Seeds 0, 1 and 2.

**Overall score** 57.24 ± 0.69 / 100 · **Success rate** 50.02% ± 0.76 percentage points.

| Dimension | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---:|---:|---:|---:|
| Generalization | 55.14 | 58.40 | 58.32 | 57.29 ± 1.52 |
| Precision | 48.60 | 48.52 | 53.80 | 50.31 ± 2.47 |
| Long-Horizon | 54.67 | 54.59 | 52.04 | 53.77 ± 1.22 |
| Memory | 69.17 | 70.07 | 71.73 | 70.32 ± 1.06 |
| Open | 54.34 | 54.71 | 54.46 | 54.50 ± 0.16 |
| Overall | 56.38 | 57.26 | 58.07 | 57.24 ± 0.69 |

The five dimensions have equal weight.

## Success rates (%)

| Dimension | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---:|---:|---:|---:|
| Generalization | 49.50 | 52.33 | 53.17 | 51.67 ± 1.57 |
| Precision | 40.00 | 40.00 | 46.00 | 42.00 ± 2.83 |
| Long-Horizon | 41.75 | 42.75 | 39.00 | 41.17 ± 1.59 |
| Memory | 68.33 | 68.67 | 71.00 | 69.33 ± 1.19 |
| Open | 45.75 | 46.50 | 45.50 | 45.92 ± 0.42 |
| Overall | 49.07 | 50.05 | 50.93 | 50.02 ± 0.76 |

## Scoring

Each generalization task combines 25 standard and 25 randomized episodes. Each other task has 50 episodes. The RoboDojo summarizer averages task scores within each dimension and then averages the five dimensions. Success rates follow the same weighting. All statistics use unrounded values.

## Results by configuration

| Configuration | Seed 0 | Seed 1 | Seed 2 | Score (mean ± SD) |
|---|---:|---:|---:|---:|
| `align_blocks` | 46/50 · 92.00 | 47/50 · 94.00 | 46/50 · 92.00 | 92.67 ± 0.94 |
| `arrange_largest_number` | 18/25 · 76.00 | 17/25 · 74.60 | 17/25 · 73.00 | 74.53 ± 1.23 |
| `arrange_largest_number_random` | 14/25 · 60.60 | 17/25 · 74.80 | 17/25 · 74.20 | 69.87 ± 6.56 |
| `build_tower` | 47/50 · 94.80 | 44/50 · 89.60 | 45/50 · 91.40 | 91.93 ± 2.16 |
| `classify_objects` | 28/50 · 63.70 | 25/50 · 58.70 | 17/50 · 45.70 | 56.03 ± 7.59 |
| `classify_objects_by_language` | 1/50 · 8.80 | 0/50 · 9.00 | 4/50 · 13.00 | 10.27 ± 1.93 |
| `cover_blocks` | 49/50 · 98.60 | 47/50 · 94.90 | 50/50 · 100.00 | 97.83 ± 2.15 |
| `deposit_coin` | 38/50 · 80.80 | 35/50 · 75.60 | 38/50 · 80.80 | 79.07 ± 2.45 |
| `fasten_screws` | 12/50 · 51.40 | 13/50 · 55.60 | 15/50 · 59.60 | 55.53 ± 3.35 |
| `fill_egg_holder` | 0/50 · 14.30 | 2/50 · 22.10 | 2/50 · 22.60 | 19.67 ± 3.80 |
| `fill_pen_holder` | 6/50 · 31.50 | 9/50 · 40.60 | 15/50 · 50.00 | 40.70 ± 7.55 |
| `fold_clothes` | 22/25 · 88.80 | 19/25 · 78.40 | 17/25 · 72.80 | 80.00 ± 6.63 |
| `fold_clothes_random` | 21/25 · 86.40 | 21/25 · 87.20 | 24/25 · 96.80 | 90.13 ± 4.73 |
| `general_pickup` | 41/50 · 82.00 | 40/50 · 80.00 | 32/50 · 64.00 | 75.33 ± 8.06 |
| `hang_mugs` | 4/25 · 38.40 | 2/25 · 34.40 | 10/25 · 53.40 | 42.07 ± 8.18 |
| `hang_mugs_random` | 1/25 · 7.40 | 3/25 · 19.40 | 0/25 · 2.40 | 9.73 ± 7.13 |
| `imitate_sorting_sequence` | 26/50 · 56.40 | 30/50 · 67.50 | 36/50 · 76.40 | 66.77 ± 8.18 |
| `insert_key` | 0/50 · 15.00 | 0/50 · 15.00 | 0/50 · 15.00 | 15.00 ± 0.00 |
| `insert_tubes` | 21/50 · 62.80 | 26/50 · 68.40 | 32/50 · 75.60 | 68.93 ± 5.24 |
| `make_kong` | 29/50 · 58.00 | 22/50 · 44.00 | 24/50 · 48.00 | 50.00 ± 5.89 |
| `make_toast` | 12/25 · 54.00 | 16/25 · 70.00 | 18/25 · 77.00 | 67.00 ± 9.63 |
| `make_toast_random` | 1/25 · 7.00 | 5/25 · 24.00 | 3/25 · 21.00 | 17.33 ± 7.41 |
| `match_and_pick_from_conveyor` | 33/50 · 66.00 | 37/50 · 74.00 | 33/50 · 66.00 | 68.67 ± 3.77 |
| `organize_table` | 16/50 · 81.00 | 23/50 · 82.50 | 19/50 · 80.50 | 81.33 ± 0.85 |
| `pack_objects_into_box` | 3/25 · 42.20 | 7/25 · 52.20 | 7/25 · 52.60 | 49.00 ± 4.81 |
| `pack_objects_into_box_random` | 1/25 · 22.60 | 4/25 · 38.40 | 2/25 · 39.20 | 33.40 ± 7.64 |
| `pick_from_conveyor_by_image` | 29/50 · 58.00 | 28/50 · 56.00 | 24/50 · 48.00 | 54.00 ± 4.32 |
| `play_Xylophone` | 15/50 · 30.00 | 17/50 · 34.00 | 25/50 · 50.00 | 38.00 ± 8.64 |
| `play_stacking_toy` | 0/50 · 0.00 | 0/50 · 0.00 | 0/50 · 0.00 | 0.00 ± 0.00 |
| `play_tic_tac_toe` | 40/50 · 91.30 | 42/50 · 91.80 | 44/50 · 95.00 | 92.70 ± 1.64 |
| `plug_in_charger` | 0/50 · 0.00 | 0/50 · 0.00 | 0/50 · 0.00 | 0.00 ± 0.00 |
| `pour_balls_into_vase` | 27/50 · 54.00 | 25/50 · 50.00 | 29/50 · 58.00 | 54.00 ± 3.27 |
| `pour_by_language` | 11/50 · 38.40 | 21/50 · 54.00 | 20/50 · 55.40 | 49.27 ± 7.71 |
| `pour_liquid_into_cup` | 18/25 · 72.00 | 19/25 · 76.00 | 20/25 · 80.00 | 76.00 ± 3.27 |
| `pour_liquid_into_cup_random` | 24/25 · 96.00 | 23/25 · 92.00 | 23/25 · 92.00 | 93.33 ± 1.89 |
| `press_by_number` | 46/50 · 92.00 | 49/50 · 98.00 | 45/50 · 90.00 | 93.33 ± 3.40 |
| `push_T` | 3/25 · 12.00 | 4/25 · 16.00 | 7/25 · 28.00 | 18.67 ± 6.80 |
| `push_T_random` | 2/25 · 8.00 | 7/25 · 28.00 | 2/25 · 8.00 | 14.67 ± 9.43 |
| `put_bottles_into_dustbin` | 48/50 · 97.60 | 48/50 · 97.00 | 35/50 · 74.50 | 89.70 ± 10.75 |
| `solve_equation` | 4/50 · 8.00 | 3/50 · 6.00 | 8/50 · 16.00 | 10.00 ± 4.32 |
| `sort_nesting_dolls_by_size` | 7/25 · 28.00 | 8/25 · 32.00 | 6/25 · 24.00 | 28.00 ± 3.27 |
| `sort_nesting_dolls_by_size_random` | 10/25 · 40.00 | 8/25 · 32.00 | 6/25 · 24.00 | 32.00 ± 6.53 |
| `stack_blocks` | 24/25 · 96.60 | 25/25 · 100.00 | 25/25 · 100.00 | 98.87 ± 1.60 |
| `stack_blocks_by_language` | 49/50 · 98.00 | 45/50 · 91.20 | 48/50 · 96.80 | 95.33 ± 2.96 |
| `stack_blocks_random` | 25/25 · 100.00 | 25/25 · 100.00 | 25/25 · 100.00 | 100.00 ± 0.00 |
| `stack_bowls` | 24/25 · 96.60 | 24/25 · 96.00 | 23/25 · 93.20 | 95.27 ± 1.48 |
| `stack_bowls_random` | 23/25 · 93.20 | 22/25 · 89.80 | 24/25 · 96.00 | 93.00 ± 2.54 |
| `store_laptop_and_headphones` | 22/25 · 95.20 | 21/25 · 92.80 | 22/25 · 95.20 | 94.40 ± 1.13 |
| `store_laptop_and_headphones_random` | 9/25 · 66.40 | 12/25 · 73.60 | 14/25 · 68.80 | 69.60 ± 2.99 |
| `store_tools_in_toolbox` | 2/50 · 49.50 | 2/50 · 47.50 | 0/50 · 50.50 | 49.17 ± 1.25 |
| `swap_T` | 15/50 · 30.00 | 9/50 · 18.00 | 15/50 · 30.00 | 26.00 ± 5.66 |
| `swap_blocks` | 36/50 · 72.00 | 34/50 · 68.00 | 34/50 · 68.00 | 69.33 ± 1.89 |
| `sweep_blocks` | 9/25 · 36.00 | 5/25 · 20.00 | 4/25 · 16.00 | 24.00 ± 8.64 |
| `sweep_blocks_random` | 0/25 · 0.00 | 0/25 · 0.00 | 3/25 · 12.00 | 4.00 ± 5.66 |

## Audit files

The [official summary](evidence/local_summary.md) covers Seeds 0, 1 and 2. [Episode rows](evidence/local_episodes.csv)
preserve the recorded layout ID, success flag, score and source JSON digest.
Layout hashes use sorted, compact JSON from the corresponding ARX5 seed directory.

Run `python evidence/rebuild.py /path/to/RoboDojo` with RoboDojo revision
`d419d611ff7c5541be986c43e63420fa70e792c8`. The script restores the 162
result files using [deduplicated headers](evidence/run_headers.csv), verifies
their original SHA-256 values and compares the official summary byte for byte.

## Checking layouts and inference files

To check the layout records against a local asset installation, run
`python evidence/check_layouts.py /path/to/RoboDojo/Assets`. To check the
current inference files in a full XPolicyLab checkout, run
`sha256sum -c evidence/evaluation.sha256` from the policy directory.
