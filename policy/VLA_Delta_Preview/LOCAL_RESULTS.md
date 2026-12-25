# VLA-Delta-0.5-Preview-Robodojo local simulation results

RoboDojo revision `d419d61`, Dual ARX5, end-effector control, 15 actions per prediction.

## Scores

We evaluated **VLA-Delta-0.5-Preview** locally on 42 RoboDojo tasks across 54 configurations and 3 random seeds.

**Overall score** 57.65 ± 0.11 / 100 · **Success rate** 50.43% ± 0.27 percentage points.

| Dimension | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---:|---:|---:|---:|
| Generalization | 57.18 | 58.67 | 56.29 | 57.38 ± 0.98 |
| Precision | 49.15 | 48.80 | 54.17 | 50.71 ± 2.46 |
| Long-Horizon | 53.60 | 54.24 | 54.15 | 54.00 ± 0.28 |
| Memory | 72.68 | 72.38 | 70.32 | 71.79 ± 1.05 |
| Open | 55.99 | 53.38 | 53.74 | 54.37 ± 1.16 |
| Overall | 57.72 | 57.49 | 57.73 | 57.65 ± 0.11 |

Values are means and population standard deviations across evaluation seeds 0, 1 and 2. The five dimensions have equal weight.

## Success rates (%)

| Dimension | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---:|---:|---:|---:|
| Generalization | 50.50 | 52.33 | 50.00 | 50.94 ± 1.00 |
| Precision | 41.25 | 40.50 | 46.25 | 42.67 ± 2.55 |
| Long-Horizon | 40.00 | 42.00 | 41.75 | 41.25 ± 0.89 |
| Memory | 71.33 | 71.00 | 69.33 | 70.56 ± 0.87 |
| Open | 48.00 | 45.50 | 46.75 | 46.75 ± 1.02 |
| Overall | 50.22 | 50.27 | 50.82 | 50.43 ± 0.27 |

## Scoring

For each seed, each generalization task combines 25 standard and 25 randomized episodes. Each other task has 50 episodes. The RoboDojo summarizer averages task scores within each dimension and then averages the five dimensions. Success rates follow the same weighting. All statistics use unrounded values.

## Results by configuration

Each seed column shows successes / episodes and the score out of 100.

| Configuration | Seed 0 | Seed 1 | Seed 2 | Score (mean ± SD) |
|---|---:|---:|---:|---:|
| `align_blocks` | 48/50 · 96.00 | 45/50 · 90.00 | 48/50 · 96.00 | 94.00 ± 2.83 |
| `arrange_largest_number` | 17/25 · 73.00 | 17/25 · 75.60 | 19/25 · 79.80 | 76.13 ± 2.80 |
| `arrange_largest_number_random` | 16/25 · 68.80 | 18/25 · 76.80 | 18/25 · 78.00 | 74.53 ± 4.08 |
| `build_tower` | 48/50 · 96.20 | 45/50 · 91.40 | 42/50 · 87.20 | 91.60 ± 3.68 |
| `classify_objects` | 24/50 · 56.50 | 29/50 · 65.60 | 21/50 · 52.70 | 58.27 ± 5.41 |
| `classify_objects_by_language` | 0/50 · 3.00 | 1/50 · 6.80 | 0/50 · 7.00 | 5.60 ± 1.84 |
| `cover_blocks` | 50/50 · 100.00 | 49/50 · 98.30 | 50/50 · 100.00 | 99.43 ± 0.80 |
| `deposit_coin` | 41/50 · 85.60 | 34/50 · 74.40 | 38/50 · 80.40 | 80.13 ± 4.58 |
| `fasten_screws` | 6/50 · 42.00 | 8/50 · 46.00 | 16/50 · 61.20 | 49.73 ± 8.27 |
| `fill_egg_holder` | 0/50 · 18.50 | 0/50 · 19.90 | 1/50 · 21.00 | 19.80 ± 1.02 |
| `fill_pen_holder` | 9/50 · 36.20 | 11/50 · 37.00 | 12/50 · 44.80 | 39.33 ± 3.88 |
| `fold_clothes` | 21/25 · 84.80 | 17/25 · 73.60 | 19/25 · 79.20 | 79.20 ± 4.57 |
| `fold_clothes_random` | 23/25 · 93.60 | 21/25 · 86.40 | 24/25 · 96.80 | 92.27 ± 4.35 |
| `general_pickup` | 42/50 · 84.00 | 38/50 · 76.00 | 32/50 · 64.00 | 74.67 ± 8.22 |
| `hang_mugs` | 6/25 · 40.00 | 3/25 · 33.00 | 8/25 · 50.60 | 41.20 ± 7.24 |
| `hang_mugs_random` | 0/25 · 9.40 | 1/25 · 10.40 | 0/25 · 8.40 | 9.40 ± 0.82 |
| `imitate_sorting_sequence` | 27/50 · 62.10 | 29/50 · 66.00 | 33/50 · 71.90 | 66.67 ± 4.03 |
| `insert_key` | 0/50 · 15.00 | 0/50 · 15.00 | 0/50 · 15.00 | 15.00 ± 0.00 |
| `insert_tubes` | 24/50 · 62.40 | 27/50 · 67.60 | 31/50 · 73.60 | 67.87 ± 4.58 |
| `make_kong` | 24/50 · 48.00 | 22/50 · 44.00 | 22/50 · 44.00 | 45.33 ± 1.89 |
| `make_toast` | 12/25 · 60.00 | 16/25 · 73.00 | 17/25 · 77.00 | 70.00 ± 7.26 |
| `make_toast_random` | 1/25 · 11.00 | 4/25 · 20.00 | 1/25 · 12.00 | 14.33 ± 4.03 |
| `match_and_pick_from_conveyor` | 39/50 · 78.00 | 39/50 · 78.00 | 32/50 · 64.00 | 73.33 ± 6.60 |
| `organize_table` | 11/50 · 76.00 | 18/50 · 79.50 | 20/50 · 81.00 | 78.83 ± 2.09 |
| `pack_objects_into_box` | 4/25 · 46.20 | 7/25 · 50.60 | 8/25 · 55.60 | 50.80 ± 3.84 |
| `pack_objects_into_box_random` | 7/25 · 48.80 | 5/25 · 48.20 | 4/25 · 44.20 | 47.07 ± 2.04 |
| `pick_from_conveyor_by_image` | 30/50 · 60.00 | 25/50 · 50.00 | 28/50 · 56.00 | 55.33 ± 4.11 |
| `play_Xylophone` | 21/50 · 42.00 | 19/50 · 38.00 | 25/50 · 50.00 | 43.33 ± 4.99 |
| `play_stacking_toy` | 0/50 · 0.00 | 0/50 · 0.00 | 0/50 · 0.00 | 0.00 ± 0.00 |
| `play_tic_tac_toe` | 44/50 · 96.00 | 40/50 · 91.20 | 45/50 · 95.10 | 94.10 ± 2.08 |
| `plug_in_charger` | 0/50 · 0.00 | 0/50 · 0.00 | 0/50 · 0.00 | 0.00 ± 0.00 |
| `pour_balls_into_vase` | 25/50 · 50.00 | 29/50 · 58.00 | 33/50 · 66.00 | 58.00 ± 6.53 |
| `pour_by_language` | 14/50 · 48.00 | 18/50 · 48.20 | 19/50 · 47.60 | 47.93 ± 0.25 |
| `pour_liquid_into_cup` | 19/25 · 76.00 | 20/25 · 80.00 | 19/25 · 76.00 | 77.33 ± 1.89 |
| `pour_liquid_into_cup_random` | 24/25 · 96.00 | 23/25 · 92.00 | 21/25 · 84.00 | 90.67 ± 4.99 |
| `press_by_number` | 48/50 · 96.00 | 46/50 · 92.00 | 49/50 · 98.00 | 95.33 ± 2.49 |
| `push_T` | 3/25 · 12.00 | 2/25 · 8.00 | 4/25 · 16.00 | 12.00 ± 3.27 |
| `push_T_random` | 2/25 · 8.00 | 3/25 · 12.00 | 1/25 · 4.00 | 8.00 ± 3.27 |
| `put_bottles_into_dustbin` | 48/50 · 97.60 | 48/50 · 96.70 | 46/50 · 94.60 | 96.30 ± 1.26 |
| `solve_equation` | 5/50 · 10.00 | 4/50 · 8.00 | 5/50 · 10.00 | 9.33 ± 0.94 |
| `sort_nesting_dolls_by_size` | 7/25 · 28.00 | 9/25 · 36.00 | 6/25 · 24.00 | 29.33 ± 4.99 |
| `sort_nesting_dolls_by_size_random` | 8/25 · 32.00 | 11/25 · 44.00 | 5/25 · 20.00 | 32.00 ± 9.80 |
| `stack_blocks` | 25/25 · 100.00 | 24/25 · 96.00 | 25/25 · 100.00 | 98.67 ± 1.89 |
| `stack_blocks_by_language` | 49/50 · 98.40 | 49/50 · 98.00 | 48/50 · 96.80 | 97.73 ± 0.68 |
| `stack_blocks_random` | 25/25 · 100.00 | 25/25 · 100.00 | 25/25 · 100.00 | 100.00 ± 0.00 |
| `stack_bowls` | 24/25 · 96.60 | 24/25 · 96.60 | 23/25 · 93.20 | 95.47 ± 1.60 |
| `stack_bowls_random` | 22/25 · 89.80 | 24/25 · 96.60 | 22/25 · 89.80 | 92.07 ± 3.21 |
| `store_laptop_and_headphones` | 21/25 · 93.60 | 21/25 · 94.40 | 18/25 · 87.20 | 91.73 ± 3.22 |
| `store_laptop_and_headphones_random` | 8/25 · 72.80 | 9/25 · 64.80 | 12/25 · 71.20 | 69.60 ± 3.46 |
| `store_tools_in_toolbox` | 4/50 · 48.50 | 2/50 · 50.00 | 7/50 · 52.50 | 50.33 ± 1.65 |
| `swap_T` | 17/50 · 34.00 | 10/50 · 20.00 | 13/50 · 26.00 | 26.67 ± 5.73 |
| `swap_blocks` | 33/50 · 66.00 | 40/50 · 80.00 | 31/50 · 62.00 | 69.33 ± 7.72 |
| `sweep_blocks` | 8/25 · 32.00 | 8/25 · 32.00 | 1/25 · 4.00 | 22.67 ± 13.20 |
| `sweep_blocks_random` | 0/25 · 0.00 | 2/25 · 8.00 | 0/25 · 0.00 | 2.67 ± 3.77 |

## Audit files

The [official summary](evidence/local_summary.md) covers simulation with unified action postprocessing. [Episode rows](evidence/local_episodes.csv)
preserve the recorded layout ID, success flag, score and source JSON digest.
Layout hashes use sorted, compact JSON from the corresponding ARX5 seed directory.

Run `python evidence/rebuild.py /path/to/RoboDojo` with RoboDojo revision
`d419d611ff7c5541be986c43e63420fa70e792c8`. The script restores the 162
result files using [deduplicated headers](evidence/run_headers.csv), verifies
their original SHA-256 values and compares the official summary byte for byte.
It groups the three seed-specific policy directory names under one label.

## Checking layouts and inference files

To check the layout records against a local asset installation, run
`python evidence/check_layouts.py /path/to/RoboDojo/Assets`. To check the
inference files in a full XPolicyLab checkout, run
`sha256sum -c evidence/evaluation.sha256` from the policy directory.
