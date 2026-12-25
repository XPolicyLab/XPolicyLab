# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VLA_Delta_local_source (arx_x5) | 100% | 51.67 ±1.57 | 57.29 ±1.52 | 42.00 ±2.83 | 50.31 ±2.47 | 41.17 ±1.59 | 53.77 ±1.22 | 69.33 ±1.19 | 70.32 ±1.06 | 45.92 ±0.42 | 54.50 ±0.16 | 50.02 ±0.76 | 57.24 ±0.69 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VLA_Delta_local_source (arx_x5) | 56.56 ±1.50 | 62.32 ±1.05 | 46.78 ±2.27 | 52.26 ±2.47 | -9.78 | -10.06 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### VLA_Delta_local_source (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 96 | 96.60 | 96 | 96.00 | 92 | 93.20 | 95 ±2 | 95.27 ±1.70 |
| <nobr>stack_bowls_random</nobr> | 92 | 93.20 | 88 | 89.80 | 96 | 96.00 | 92 ±4 | 93.00 ±3.10 |
| <nobr>push_T</nobr> | 12 | 12.00 | 16 | 16.00 | 28 | 28.00 | 19 ±8 | 18.67 ±8.00 |
| <nobr>push_T_random</nobr> | 8 | 8.00 | 28 | 28.00 | 8 | 8.00 | 15 ±10 | 14.67 ±10.00 |
| <nobr>pack_objects_into_box</nobr> | 12 | 42.20 | 28 | 52.20 | 28 | 52.60 | 23 ±8 | 49.00 ±5.20 |
| <nobr>pack_objects_into_box_random</nobr> | 4 | 22.60 | 16 | 38.40 | 8 | 39.20 | 9 ±6 | 33.40 ±8.30 |
| <nobr>fold_clothes</nobr> | 88 | 88.80 | 76 | 78.40 | 68 | 72.80 | 77 ±10 | 80.00 ±8.00 |
| <nobr>fold_clothes_random</nobr> | 84 | 86.40 | 84 | 87.20 | 96 | 96.80 | 88 ±6 | 90.13 ±5.20 |
| <nobr>hang_mugs</nobr> | 16 | 38.40 | 8 | 34.40 | 40 | 53.40 | 21 ±16 | 42.07 ±9.50 |
| <nobr>hang_mugs_random</nobr> | 4 | 7.40 | 12 | 19.40 | 0 | 2.40 | 5 ±6 | 9.73 ±8.50 |
| <nobr>sweep_blocks</nobr> | 36 | 36.00 | 20 | 20.00 | 16 | 16.00 | 24 ±10 | 24.00 ±10.00 |
| <nobr>sweep_blocks_random</nobr> | 0 | 0.00 | 0 | 0.00 | 12 | 12.00 | 4 ±6 | 4.00 ±6.00 |
| <nobr>pour_liquid_into_cup</nobr> | 72 | 72.00 | 76 | 76.00 | 80 | 80.00 | 76 ±4 | 76.00 ±4.00 |
| <nobr>pour_liquid_into_cup_random</nobr> | 96 | 96.00 | 92 | 92.00 | 92 | 92.00 | 93 ±2 | 93.33 ±2.00 |
| <nobr>make_toast</nobr> | 48 | 54.00 | 64 | 70.00 | 72 | 77.00 | 61 ±12 | 67.00 ±11.50 |
| <nobr>make_toast_random</nobr> | 4 | 7.00 | 20 | 24.00 | 12 | 21.00 | 12 ±8 | 17.33 ±8.50 |
| <nobr>arrange_largest_number</nobr> | 72 | 76.00 | 68 | 74.60 | 68 | 73.00 | 69 ±2 | 74.53 ±1.50 |
| <nobr>arrange_largest_number_random</nobr> | 56 | 60.60 | 68 | 74.80 | 68 | 74.20 | 64 ±6 | 69.87 ±7.10 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 28 | 28.00 | 32 | 32.00 | 24 | 24.00 | 28 ±4 | 28.00 ±4.00 |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 40 | 40.00 | 32 | 32.00 | 24 | 24.00 | 32 ±8 | 32.00 ±8.00 |
| <nobr>store_laptop_and_headphones</nobr> | 88 | 95.20 | 84 | 92.80 | 88 | 95.20 | 87 ±2 | 94.40 ±1.20 |
| <nobr>store_laptop_and_headphones_random</nobr> | 36 | 66.40 | 48 | 73.60 | 56 | 68.80 | 47 ±10 | 69.60 ±3.60 |
| <nobr>stack_blocks</nobr> | 96 | 96.60 | 100 | 100.00 | 100 | 100.00 | 99 ±2 | 98.87 ±1.70 |
| <nobr>stack_blocks_random</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| **Avg Standard** | 55.3 | 61.32 | 55.7 | 61.87 | 58.7 | 63.77 | 57 ±2 | 62.32 ±1.23 |
| **Avg Random** | 43.7 | 48.97 | 49.0 | 54.93 | 47.7 | 52.87 | 47 ±3 | 52.26 ±2.98 |

## VLA_Delta_local_source (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 92 | 92.00 | 94 | 94.00 | 92 | 92.00 | 93 ±1 | 92.67 ±1.00 |
| <nobr>arrange_largest_number</nobr> | 64 | 68.30 | 68 | 74.70 | 68 | 73.60 | 67 ±2 | 72.20 ±3.20 |
| <nobr>build_tower</nobr> | 94 | 94.80 | 88 | 89.60 | 90 | 91.40 | 91 ±3 | 91.93 ±2.60 |
| <nobr>classify_objects</nobr> | 56 | 63.70 | 50 | 58.70 | 34 | 45.70 | 47 ±11 | 56.03 ±9.00 |
| <nobr>classify_objects_by_language</nobr> | 2 | 8.80 | 0 | 9.00 | 8 | 13.00 | 3 ±4 | 10.27 ±2.10 |
| <nobr>cover_blocks</nobr> | 98 | 98.60 | 94 | 94.90 | 100 | 100.00 | 97 ±3 | 97.83 ±2.55 |
| <nobr>deposit_coin</nobr> | 76 | 80.80 | 70 | 75.60 | 76 | 80.80 | 74 ±3 | 79.07 ±2.60 |
| <nobr>fasten_screws</nobr> | 24 | 51.40 | 26 | 55.60 | 30 | 59.60 | 27 ±3 | 55.53 ±4.10 |
| <nobr>fill_egg_holder</nobr> | 0 | 14.30 | 4 | 22.10 | 4 | 22.60 | 3 ±2 | 19.67 ±4.15 |
| <nobr>fill_pen_holder</nobr> | 12 | 31.50 | 18 | 40.60 | 30 | 50.00 | 20 ±9 | 40.70 ±9.25 |
| <nobr>fold_clothes</nobr> | 86 | 87.60 | 80 | 82.80 | 82 | 84.80 | 83 ±3 | 85.07 ±2.40 |
| <nobr>general_pickup</nobr> | 82 | 82.00 | 80 | 80.00 | 64 | 64.00 | 75 ±9 | 75.33 ±9.00 |
| <nobr>hang_mugs</nobr> | 10 | 22.90 | 10 | 26.90 | 20 | 27.90 | 13 ±5 | 25.90 ±2.50 |
| <nobr>imitate_sorting_sequence</nobr> | 52 | 56.40 | 60 | 67.50 | 72 | 76.40 | 61 ±10 | 66.77 ±10.00 |
| <nobr>insert_key</nobr> | 0 | 15.00 | 0 | 15.00 | 0 | 15.00 | 0 ±0 | 15.00 ±0.00 |
| <nobr>insert_tubes</nobr> | 42 | 62.80 | 52 | 68.40 | 64 | 75.60 | 53 ±11 | 68.93 ±6.40 |
| <nobr>make_kong</nobr> | 58 | 58.00 | 44 | 44.00 | 48 | 48.00 | 50 ±7 | 50.00 ±7.00 |
| <nobr>make_toast</nobr> | 26 | 30.50 | 42 | 47.00 | 42 | 49.00 | 37 ±8 | 42.17 ±9.25 |
| <nobr>match_and_pick_from_conveyor</nobr> | 66 | 66.00 | 74 | 74.00 | 66 | 66.00 | 69 ±4 | 68.67 ±4.00 |
| <nobr>organize_table</nobr> | 32 | 81.00 | 46 | 82.50 | 38 | 80.50 | 39 ±7 | 81.33 ±1.00 |
| <nobr>pack_objects_into_box</nobr> | 8 | 32.40 | 22 | 45.30 | 18 | 45.90 | 16 ±7 | 41.20 ±6.75 |
| <nobr>pick_from_conveyor_by_image</nobr> | 58 | 58.00 | 56 | 56.00 | 48 | 48.00 | 54 ±5 | 54.00 ±5.00 |
| <nobr>play_Xylophone</nobr> | 30 | 30.00 | 34 | 34.00 | 50 | 50.00 | 38 ±10 | 38.00 ±10.00 |
| <nobr>play_stacking_toy</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>play_tic_tac_toe</nobr> | 80 | 91.30 | 84 | 91.80 | 88 | 95.00 | 84 ±4 | 92.70 ±1.85 |
| <nobr>plug_in_charger</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>pour_balls_into_vase</nobr> | 54 | 54.00 | 50 | 50.00 | 58 | 58.00 | 54 ±4 | 54.00 ±4.00 |
| <nobr>pour_by_language</nobr> | 22 | 38.40 | 42 | 54.00 | 40 | 55.40 | 35 ±10 | 49.27 ±8.50 |
| <nobr>pour_liquid_into_cup</nobr> | 84 | 84.00 | 84 | 84.00 | 86 | 86.00 | 85 ±1 | 84.67 ±1.00 |
| <nobr>press_by_number</nobr> | 92 | 92.00 | 98 | 98.00 | 90 | 90.00 | 93 ±4 | 93.33 ±4.00 |
| <nobr>push_T</nobr> | 10 | 10.00 | 22 | 22.00 | 18 | 18.00 | 17 ±6 | 16.67 ±6.00 |
| <nobr>put_bottles_into_dustbin</nobr> | 96 | 97.60 | 96 | 97.00 | 70 | 74.50 | 87 ±13 | 89.70 ±11.55 |
| <nobr>solve_equation</nobr> | 8 | 8.00 | 6 | 6.00 | 16 | 16.00 | 10 ±5 | 10.00 ±5.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 34 | 34.00 | 32 | 32.00 | 24 | 24.00 | 30 ±5 | 30.00 ±5.00 |
| <nobr>stack_blocks</nobr> | 98 | 98.30 | 100 | 100.00 | 100 | 100.00 | 99 ±1 | 99.43 ±0.85 |
| <nobr>stack_blocks_by_language</nobr> | 98 | 98.00 | 90 | 91.20 | 96 | 96.80 | 95 ±4 | 95.33 ±3.40 |
| <nobr>stack_bowls</nobr> | 94 | 94.90 | 92 | 92.90 | 94 | 94.60 | 93 ±1 | 94.13 ±1.00 |
| <nobr>store_laptop_and_headphones</nobr> | 62 | 80.80 | 66 | 83.20 | 72 | 82.00 | 67 ±5 | 82.00 ±1.20 |
| <nobr>store_tools_in_toolbox</nobr> | 4 | 49.50 | 4 | 47.50 | 0 | 50.50 | 3 ±2 | 49.17 ±1.50 |
| <nobr>swap_T</nobr> | 30 | 30.00 | 18 | 18.00 | 30 | 30.00 | 26 ±6 | 26.00 ±6.00 |
| <nobr>swap_blocks</nobr> | 72 | 72.00 | 68 | 68.00 | 68 | 68.00 | 69 ±2 | 69.33 ±2.00 |
| <nobr>sweep_blocks</nobr> | 18 | 18.00 | 10 | 10.00 | 14 | 14.00 | 14 ±4 | 14.00 ±4.00 |
| **Avg (per seed)** | 48.2 | 55.66 | 49.4 | 56.76 | 50.2 | 57.44 | 49 ±1 | 56.62 ±0.89 |

