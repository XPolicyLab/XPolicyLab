# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VLA_Delta_local_source (arx_x5) | 100% | 50.94 ±1.00 | 57.38 ±0.98 | 42.67 ±2.55 | 50.71 ±2.46 | 41.25 ±0.89 | 54.00 ±0.28 | 70.56 ±0.87 | 71.79 ±1.05 | 46.75 ±1.02 | 54.37 ±1.16 | 50.43 ±0.27 | 57.65 ±0.11 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VLA_Delta_local_source (arx_x5) | 55.78 ±0.16 | 62.04 ±0.25 | 46.11 ±1.85 | 52.72 ±1.73 | -9.67 | -9.33 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### VLA_Delta_local_source (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 96 | 96.60 | 96 | 96.60 | 92 | 93.20 | 95 ±2 | 95.47 ±1.70 |
| <nobr>stack_bowls_random</nobr> | 88 | 89.80 | 96 | 96.60 | 88 | 89.80 | 91 ±4 | 92.07 ±3.40 |
| <nobr>push_T</nobr> | 12 | 12.00 | 8 | 8.00 | 16 | 16.00 | 12 ±4 | 12.00 ±4.00 |
| <nobr>push_T_random</nobr> | 8 | 8.00 | 12 | 12.00 | 4 | 4.00 | 8 ±4 | 8.00 ±4.00 |
| <nobr>pack_objects_into_box</nobr> | 16 | 46.20 | 28 | 50.60 | 32 | 55.60 | 25 ±8 | 50.80 ±4.70 |
| <nobr>pack_objects_into_box_random</nobr> | 28 | 48.80 | 20 | 48.20 | 16 | 44.20 | 21 ±6 | 47.07 ±2.30 |
| <nobr>fold_clothes</nobr> | 84 | 84.80 | 68 | 73.60 | 76 | 79.20 | 76 ±8 | 79.20 ±5.60 |
| <nobr>fold_clothes_random</nobr> | 92 | 93.60 | 84 | 86.40 | 96 | 96.80 | 91 ±6 | 92.27 ±5.20 |
| <nobr>hang_mugs</nobr> | 24 | 40.00 | 12 | 33.00 | 32 | 50.60 | 23 ±10 | 41.20 ±8.80 |
| <nobr>hang_mugs_random</nobr> | 0 | 9.40 | 4 | 10.40 | 0 | 8.40 | 1 ±2 | 9.40 ±1.00 |
| <nobr>sweep_blocks</nobr> | 32 | 32.00 | 32 | 32.00 | 4 | 4.00 | 23 ±14 | 22.67 ±14.00 |
| <nobr>sweep_blocks_random</nobr> | 0 | 0.00 | 8 | 8.00 | 0 | 0.00 | 3 ±4 | 2.67 ±4.00 |
| <nobr>pour_liquid_into_cup</nobr> | 76 | 76.00 | 80 | 80.00 | 76 | 76.00 | 77 ±2 | 77.33 ±2.00 |
| <nobr>pour_liquid_into_cup_random</nobr> | 96 | 96.00 | 92 | 92.00 | 84 | 84.00 | 91 ±6 | 90.67 ±6.00 |
| <nobr>make_toast</nobr> | 48 | 60.00 | 64 | 73.00 | 68 | 77.00 | 60 ±10 | 70.00 ±8.50 |
| <nobr>make_toast_random</nobr> | 4 | 11.00 | 16 | 20.00 | 4 | 12.00 | 8 ±6 | 14.33 ±4.50 |
| <nobr>arrange_largest_number</nobr> | 68 | 73.00 | 68 | 75.60 | 76 | 79.80 | 71 ±4 | 76.13 ±3.40 |
| <nobr>arrange_largest_number_random</nobr> | 64 | 68.80 | 72 | 76.80 | 72 | 78.00 | 69 ±4 | 74.53 ±4.60 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 28 | 28.00 | 36 | 36.00 | 24 | 24.00 | 29 ±6 | 29.33 ±6.00 |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 32 | 32.00 | 44 | 44.00 | 20 | 20.00 | 32 ±12 | 32.00 ±12.00 |
| <nobr>store_laptop_and_headphones</nobr> | 84 | 93.60 | 84 | 94.40 | 72 | 87.20 | 80 ±6 | 91.73 ±3.60 |
| <nobr>store_laptop_and_headphones_random</nobr> | 32 | 72.80 | 36 | 64.80 | 48 | 71.20 | 39 ±8 | 69.60 ±4.00 |
| <nobr>stack_blocks</nobr> | 100 | 100.00 | 96 | 96.00 | 100 | 100.00 | 99 ±2 | 98.67 ±2.00 |
| <nobr>stack_blocks_random</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| **Avg Standard** | 55.7 | 61.85 | 56.0 | 62.40 | 55.7 | 61.88 | 56 ±0 | 62.04 ±0.27 |
| **Avg Random** | 45.3 | 52.52 | 48.7 | 54.93 | 44.3 | 50.70 | 46 ±2 | 52.72 ±2.12 |

## VLA_Delta_local_source (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 96 | 96.00 | 90 | 90.00 | 96 | 96.00 | 94 ±3 | 94.00 ±3.00 |
| <nobr>arrange_largest_number</nobr> | 66 | 70.90 | 70 | 76.20 | 74 | 78.90 | 70 ±4 | 75.33 ±4.00 |
| <nobr>build_tower</nobr> | 96 | 96.20 | 90 | 91.40 | 84 | 87.20 | 90 ±6 | 91.60 ±4.50 |
| <nobr>classify_objects</nobr> | 48 | 56.50 | 58 | 65.60 | 42 | 52.70 | 49 ±8 | 58.27 ±6.45 |
| <nobr>classify_objects_by_language</nobr> | 0 | 3.00 | 2 | 6.80 | 0 | 7.00 | 1 ±1 | 5.60 ±2.00 |
| <nobr>cover_blocks</nobr> | 100 | 100.00 | 98 | 98.30 | 100 | 100.00 | 99 ±1 | 99.43 ±0.85 |
| <nobr>deposit_coin</nobr> | 82 | 85.60 | 68 | 74.40 | 76 | 80.40 | 75 ±7 | 80.13 ±5.60 |
| <nobr>fasten_screws</nobr> | 12 | 42.00 | 16 | 46.00 | 32 | 61.20 | 20 ±10 | 49.73 ±9.60 |
| <nobr>fill_egg_holder</nobr> | 0 | 18.50 | 0 | 19.90 | 2 | 21.00 | 1 ±1 | 19.80 ±1.25 |
| <nobr>fill_pen_holder</nobr> | 18 | 36.20 | 22 | 37.00 | 24 | 44.80 | 21 ±3 | 39.33 ±4.30 |
| <nobr>fold_clothes</nobr> | 88 | 89.20 | 76 | 80.00 | 86 | 88.00 | 83 ±6 | 85.73 ±4.60 |
| <nobr>general_pickup</nobr> | 84 | 84.00 | 76 | 76.00 | 64 | 64.00 | 75 ±10 | 74.67 ±10.00 |
| <nobr>hang_mugs</nobr> | 12 | 24.70 | 8 | 21.70 | 16 | 29.50 | 12 ±4 | 25.30 ±3.90 |
| <nobr>imitate_sorting_sequence</nobr> | 54 | 62.10 | 58 | 66.00 | 66 | 71.90 | 59 ±6 | 66.67 ±4.90 |
| <nobr>insert_key</nobr> | 0 | 15.00 | 0 | 15.00 | 0 | 15.00 | 0 ±0 | 15.00 ±0.00 |
| <nobr>insert_tubes</nobr> | 48 | 62.40 | 54 | 67.60 | 62 | 73.60 | 55 ±7 | 67.87 ±5.60 |
| <nobr>make_kong</nobr> | 48 | 48.00 | 44 | 44.00 | 44 | 44.00 | 45 ±2 | 45.33 ±2.00 |
| <nobr>make_toast</nobr> | 26 | 35.50 | 40 | 46.50 | 36 | 44.50 | 34 ±7 | 42.17 ±5.50 |
| <nobr>match_and_pick_from_conveyor</nobr> | 78 | 78.00 | 78 | 78.00 | 64 | 64.00 | 73 ±7 | 73.33 ±7.00 |
| <nobr>organize_table</nobr> | 22 | 76.00 | 36 | 79.50 | 40 | 81.00 | 33 ±9 | 78.83 ±2.50 |
| <nobr>pack_objects_into_box</nobr> | 22 | 47.50 | 24 | 49.40 | 24 | 49.90 | 23 ±1 | 48.93 ±1.20 |
| <nobr>pick_from_conveyor_by_image</nobr> | 60 | 60.00 | 50 | 50.00 | 56 | 56.00 | 55 ±5 | 55.33 ±5.00 |
| <nobr>play_Xylophone</nobr> | 42 | 42.00 | 38 | 38.00 | 50 | 50.00 | 43 ±6 | 43.33 ±6.00 |
| <nobr>play_stacking_toy</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>play_tic_tac_toe</nobr> | 88 | 96.00 | 80 | 91.20 | 90 | 95.10 | 86 ±5 | 94.10 ±2.40 |
| <nobr>plug_in_charger</nobr> | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 | 0 ±0 | 0.00 ±0.00 |
| <nobr>pour_balls_into_vase</nobr> | 50 | 50.00 | 58 | 58.00 | 66 | 66.00 | 58 ±8 | 58.00 ±8.00 |
| <nobr>pour_by_language</nobr> | 28 | 48.00 | 36 | 48.20 | 38 | 47.60 | 34 ±5 | 47.93 ±0.30 |
| <nobr>pour_liquid_into_cup</nobr> | 86 | 86.00 | 86 | 86.00 | 80 | 80.00 | 84 ±3 | 84.00 ±3.00 |
| <nobr>press_by_number</nobr> | 96 | 96.00 | 92 | 92.00 | 98 | 98.00 | 95 ±3 | 95.33 ±3.00 |
| <nobr>push_T</nobr> | 10 | 10.00 | 10 | 10.00 | 10 | 10.00 | 10 ±0 | 10.00 ±0.00 |
| <nobr>put_bottles_into_dustbin</nobr> | 96 | 97.60 | 96 | 96.70 | 92 | 94.60 | 95 ±2 | 96.30 ±1.50 |
| <nobr>solve_equation</nobr> | 10 | 10.00 | 8 | 8.00 | 10 | 10.00 | 9 ±1 | 9.33 ±1.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 30 | 30.00 | 40 | 40.00 | 22 | 22.00 | 31 ±9 | 30.67 ±9.00 |
| <nobr>stack_blocks</nobr> | 100 | 100.00 | 98 | 98.00 | 100 | 100.00 | 99 ±1 | 99.33 ±1.00 |
| <nobr>stack_blocks_by_language</nobr> | 98 | 98.40 | 98 | 98.00 | 96 | 96.80 | 97 ±1 | 97.73 ±0.80 |
| <nobr>stack_bowls</nobr> | 92 | 93.20 | 96 | 96.60 | 90 | 91.50 | 93 ±3 | 93.77 ±2.55 |
| <nobr>store_laptop_and_headphones</nobr> | 58 | 83.20 | 60 | 79.60 | 60 | 79.20 | 59 ±1 | 80.67 ±2.00 |
| <nobr>store_tools_in_toolbox</nobr> | 8 | 48.50 | 4 | 50.00 | 14 | 52.50 | 9 ±5 | 50.33 ±2.00 |
| <nobr>swap_T</nobr> | 34 | 34.00 | 20 | 20.00 | 26 | 26.00 | 27 ±7 | 26.67 ±7.00 |
| <nobr>swap_blocks</nobr> | 66 | 66.00 | 80 | 80.00 | 62 | 62.00 | 69 ±9 | 69.33 ±9.00 |
| <nobr>sweep_blocks</nobr> | 16 | 16.00 | 20 | 20.00 | 2 | 2.00 | 13 ±9 | 12.67 ±9.00 |
| **Avg (per seed)** | 49.2 | 56.96 | 49.5 | 56.90 | 49.9 | 57.00 | 50 ±0 | 56.95 ±0.05 |

