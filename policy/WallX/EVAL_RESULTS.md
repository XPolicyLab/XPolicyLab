# Wall-X RoboDojo Full Evaluation Results

- **Policy / Embodiment:** `WallX` (`arx_x5`, `action_type=ee`)
- **Simulator:** Official RoboDojo (`Isaac Sim 5.1`, `num_envs=10`, `eval_batch=true`)
- **Coverage:** 100% (`126 / 126` cells = 42 tasks × 3 seeds, 6,300 episodes)
- **Summary:** 5-Dimension Macro Avg **SR `45.73% ± 0.36%` / Score `52.46 ± 0.21`** (42-Task Unweighted Avg **SR `44.44% ± 0.40%` / Score `51.62 ± 0.29`**; `mean ± pstdev` across 3 seeds)

---

# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WallX (arx_x5) | 100% | 47.50 ±0.89 | 55.75 ±0.99 | 41.83 ±1.45 | 48.39 ±1.66 | 39.42 ±1.84 | 56.50 ±1.24 | 76.33 ±1.52 | 76.69 ±1.55 | 23.58 ±0.59 | 24.97 ±0.52 | 45.73 ±0.36 | 52.46 ±0.21 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WallX (arx_x5) | 53.33 ±0.54 | 61.91 ±0.60 | 41.67 ±1.52 | 49.59 ±1.51 | -11.67 | -12.32 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns follow the official RoboDojo per-task report format (`mean ± (max - min) / 2` half-range, integer-rounded SR). Existing merged 50-episode scores are unchanged.

#### WallX (arx_x5)

Per-task `Avg` columns follow the official RoboDojo per-task report format (`mean ± (max - min) / 2` half-range across the 3 seeds, integer-rounded SR).

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 96 | 96.60 | 96 | 96.00 | 100 | 100.00 | 97 ±2 | 97.53 ±2.00 |
| <nobr>stack_bowls_random</nobr> | 88 | 89.20 | 88 | 89.80 | 92 | 92.60 | 89 ±2 | 90.53 ±1.70 |
| <nobr>push_T</nobr> | 0 | 0.00 | 8 | 8.00 | 8 | 8.00 | 5 ±4 | 5.33 ±4.00 |
| <nobr>push_T_random</nobr> | 0 | 0.00 | 12 | 12.00 | 0 | 0.00 | 4 ±6 | 4.00 ±6.00 |
| <nobr>pack_objects_into_box</nobr> | 16 | 43.80 | 12 | 47.40 | 8 | 35.80 | 12 ±4 | 42.33 ±5.80 |
| <nobr>pack_objects_into_box_random</nobr> | 16 | 36.80 | 12 | 41.20 | 20 | 44.20 | 16 ±4 | 40.73 ±3.70 |
| <nobr>fold_clothes</nobr> | 76 | 80.80 | 68 | 74.40 | 68 | 74.40 | 71 ±4 | 76.53 ±3.20 |
| <nobr>fold_clothes_random</nobr> | 88 | 89.60 | 88 | 90.40 | 96 | 96.80 | 91 ±4 | 92.27 ±3.60 |
| <nobr>hang_mugs</nobr> | 52 | 65.60 | 56 | 69.60 | 52 | 65.60 | 53 ±2 | 66.93 ±2.00 |
| <nobr>hang_mugs_random</nobr> | 4 | 22.80 | 8 | 22.60 | 4 | 22.00 | 5 ±2 | 22.47 ±0.40 |
| <nobr>sweep_blocks</nobr> | 24 | 24.00 | 28 | 28.00 | 12 | 12.00 | 21 ±8 | 21.33 ±8.00 |
| <nobr>sweep_blocks_random</nobr> | 0 | 0.00 | 8 | 8.00 | 0 | 0.00 | 3 ±4 | 2.67 ±4.00 |
| <nobr>pour_liquid_into_cup</nobr> | 84 | 84.00 | 80 | 80.00 | 76 | 76.00 | 80 ±4 | 80.00 ±4.00 |
| <nobr>pour_liquid_into_cup_random</nobr> | 72 | 72.00 | 68 | 68.00 | 72 | 72.00 | 71 ±2 | 70.67 ±2.00 |
| <nobr>make_toast</nobr> | 32 | 59.00 | 24 | 51.00 | 52 | 69.00 | 36 ±14 | 59.67 ±9.00 |
| <nobr>make_toast_random</nobr> | 8 | 12.00 | 4 | 13.00 | 4 | 9.00 | 5 ±2 | 11.33 ±2.00 |
| <nobr>arrange_largest_number</nobr> | 48 | 57.60 | 52 | 62.60 | 52 | 62.60 | 51 ±2 | 60.93 ±2.50 |
| <nobr>arrange_largest_number_random</nobr> | 44 | 50.40 | 52 | 60.40 | 40 | 50.20 | 45 ±6 | 53.67 ±5.10 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 76 | 76.00 | 68 | 68.00 | 68 | 68.00 | 71 ±4 | 70.67 ±4.00 |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 68 | 68.00 | 68 | 68.00 | 52 | 52.00 | 63 ±8 | 62.67 ±8.00 |
| <nobr>store_laptop_and_headphones</nobr> | 52 | 77.60 | 68 | 83.20 | 72 | 79.20 | 64 ±10 | 80.00 ±2.80 |
| <nobr>store_laptop_and_headphones_random</nobr> | 16 | 58.40 | 44 | 72.00 | 40 | 68.80 | 33 ±14 | 66.40 ±6.80 |
| <nobr>stack_blocks</nobr> | 76 | 79.00 | 80 | 83.00 | 80 | 83.00 | 79 ±2 | 81.67 ±2.00 |
| <nobr>stack_blocks_random</nobr> | 76 | 79.60 | 72 | 75.00 | 76 | 78.40 | 75 ±2 | 77.67 ±2.30 |
| **Avg Standard** | 52.7 | 62.00 | 53.3 | 62.60 | 54.0 | 61.13 | 53 ±1 | 61.91 ±0.73 |
| **Avg Random** | 40.0 | 48.23 | 43.7 | 51.70 | 41.3 | 48.83 | 42 ±2 | 49.59 ±1.73 |

## WallX (arx_x5)

Per-task `Avg` columns follow the official RoboDojo per-task report format (`mean ± (max - min) / 2` half-range across the 3 seeds, integer-rounded SR).

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>arrange_largest_number</nobr> | 46 | 54.00 | 52 | 61.50 | 46 | 56.40 | 48 ±3 | 57.30 ±3.75 |
| <nobr>build_tower</nobr> | 96 | 96.60 | 90 | 92.00 | 90 | 91.20 | 92 ±3 | 93.27 ±2.70 |
| <nobr>classify_objects</nobr> | 68 | 72.90 | 66 | 72.80 | 58 | 65.70 | 64 ±5 | 70.47 ±3.60 |
| <nobr>classify_objects_by_language</nobr> | 14 | 24.20 | 20 | 29.00 | 30 | 39.40 | 21 ±8 | 30.87 ±7.60 |
| <nobr>cover_blocks</nobr> | 100 | 100.00 | 100 | 100.00 | 96 | 97.20 | 99 ±2 | 99.07 ±1.40 |
| <nobr>deposit_coin</nobr> | 44 | 52.40 | 36 | 45.60 | 44 | 52.00 | 41 ±4 | 50.00 ±3.40 |
| <nobr>fasten_screws</nobr> | 30 | 52.40 | 36 | 50.80 | 34 | 55.60 | 33 ±3 | 52.93 ±2.40 |
| <nobr>fill_egg_holder</nobr> | 6 | 22.60 | 0 | 18.50 | 2 | 22.20 | 3 ±3 | 21.10 ±2.05 |
| <nobr>fill_pen_holder</nobr> | 24 | 43.40 | 40 | 57.10 | 28 | 47.70 | 31 ±8 | 49.40 ±6.85 |
| <nobr>fold_clothes</nobr> | 82 | 85.20 | 78 | 82.40 | 82 | 85.60 | 81 ±2 | 84.40 ±1.60 |
| <nobr>general_pickup</nobr> | 78 | 78.00 | 84 | 84.00 | 74 | 74.00 | 79 ±5 | 78.67 ±5.00 |
| <nobr>hang_mugs</nobr> | 28 | 44.20 | 32 | 46.10 | 28 | 43.80 | 29 ±2 | 44.70 ±1.15 |
| <nobr>imitate_sorting_sequence</nobr> | 92 | 94.90 | 92 | 93.30 | 94 | 95.00 | 93 ±1 | 94.40 ±0.85 |
| <nobr>insert_key</nobr> | 0 | 15.00 | 0 | 15.00 | 2 | 16.70 | 1 ±1 | 15.57 ±0.85 |
| <nobr>insert_tubes</nobr> | 70 | 80.00 | 80 | 86.80 | 82 | 89.20 | 77 ±6 | 85.33 ±4.60 |
| <nobr>make_kong</nobr> | 60 | 60.00 | 64 | 64.00 | 66 | 66.00 | 63 ±3 | 63.33 ±3.00 |
| <nobr>make_toast</nobr> | 20 | 35.50 | 14 | 32.00 | 28 | 39.00 | 21 ±7 | 35.50 ±3.50 |
| <nobr>match_and_pick_from_conveyor</nobr> | 90 | 90.00 | 96 | 96.00 | 92 | 92.00 | 93 ±3 | 92.67 ±3.00 |
| <nobr>organize_table</nobr> | 20 | 75.00 | 34 | 78.00 | 22 | 76.00 | 25 ±7 | 76.33 ±1.50 |
| <nobr>pack_objects_into_box</nobr> | 16 | 40.30 | 12 | 44.30 | 14 | 40.00 | 14 ±2 | 41.53 ±2.15 |
| <nobr>pick_from_conveyor_by_image</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>play_Xylophone</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>play_stacking_toy</nobr> | 0 | 3.00 | 2 | 5.20 | 0 | 3.80 | 1 ±1 | 4.00 ±1.10 |
| <nobr>play_tic_tac_toe</nobr> | 42 | 69.70 | 30 | 71.30 | 26 | 68.80 | 33 ±8 | 69.93 ±1.25 |
| <nobr>plug_in_charger</nobr> | 22 | 22.00 | 14 | 14.00 | 18 | 18.00 | 18 ±4 | 18.00 ±4.00 |
| <nobr>pour_balls_into_vase</nobr> | 70 | 70.00 | 66 | 66.00 | 80 | 80.00 | 72 ±7 | 72.00 ±7.00 |
| <nobr>pour_by_language</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>pour_liquid_into_cup</nobr> | 78 | 78.00 | 74 | 74.00 | 74 | 74.00 | 75 ±2 | 75.33 ±2.00 |
| <nobr>press_by_number</nobr> | 4 | 4.00 | 4 | 4.00 | 2 | 2.00 | 3 ±1 | 3.33 ±1.00 |
| <nobr>push_T</nobr> | 0 | 0.00 | 10 | 10.00 | 4 | 4.00 | 5 ±5 | 4.67 ±5.00 |
| <nobr>put_bottles_into_dustbin</nobr> | 94 | 96.10 | 98 | 98.80 | 96 | 97.30 | 96 ±2 | 97.40 ±1.35 |
| <nobr>solve_equation</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 72 | 72.00 | 68 | 68.00 | 60 | 60.00 | 67 ±6 | 66.67 ±6.00 |
| <nobr>stack_blocks</nobr> | 76 | 79.30 | 76 | 79.00 | 78 | 80.70 | 77 ±1 | 79.67 ±0.85 |
| <nobr>stack_blocks_by_language</nobr> | 90 | 91.20 | 88 | 88.80 | 88 | 89.60 | 89 ±1 | 89.87 ±1.20 |
| <nobr>stack_bowls</nobr> | 92 | 92.90 | 92 | 92.90 | 96 | 96.30 | 93 ±2 | 94.03 ±1.70 |
| <nobr>store_laptop_and_headphones</nobr> | 34 | 68.00 | 56 | 77.60 | 56 | 74.00 | 49 ±11 | 73.20 ±4.80 |
| <nobr>store_tools_in_toolbox</nobr> | 0 | 0.50 | 0 | 0.00 | 0 | 0.50 | 0 ±0 | 0.33 ±0.25 |
| <nobr>swap_T</nobr> | 88 | 88.00 | 84 | 84.00 | 80 | 80.00 | 84 ±4 | 84.00 ±4.00 |
| <nobr>swap_blocks</nobr> | 94 | 94.00 | 84 | 84.00 | 82 | 82.00 | 87 ±6 | 86.67 ±6.00 |
| <nobr>sweep_blocks</nobr> | 12 | 12.00 | 18 | 18.00 | 6 | 6.00 | 12 ±6 | 12.00 ±6.00 |
| **Avg (per seed)** | 44.1 | 51.36 | 45.0 | 52.02 | 44.2 | 51.47 | 44 ±0 | 51.62 ±0.33 |
