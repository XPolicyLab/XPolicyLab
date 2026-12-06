# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sparse (arx_x5) | 27.0% † (34/126) | 67.00 ±0.00 | 72.90 ±0.00 | 60.00 ±0.00 | 67.44 ±0.00 | 63.25 ±0.00 | 76.45 ±0.00 | 94.00 ±0.00 | 95.27 ±0.00 |  |  | 71.06 ±0.00 | 78.01 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sparse (arx_x5) | 70.33 ±0.00 | 74.43 ±0.00 | 63.67 ±0.00 | 71.37 ±0.00 | -6.67 | -3.07 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### sparse (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 92 | 93.20 |  |  |  |  |  |  |
| <nobr>stack_bowls_random</nobr> | 96 | 96.60 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>push_T_random</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 32 | 51.80 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box_random</nobr> | 4 | 39.20 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 72 | 76.80 |  |  |  |  |  |  |
| <nobr>fold_clothes_random</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 80 | 88.00 |  |  |  |  |  |  |
| <nobr>hang_mugs_random</nobr> | 44 | 60.40 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 16 | 16.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks_random</nobr> | 16 | 16.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 56 | 56.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup_random</nobr> | 80 | 80.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 80 | 85.00 |  |  |  |  |  |  |
| <nobr>make_toast_random</nobr> | 40 | 62.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number_random</nobr> | 88 | 89.40 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 88 | 88.00 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 20 | 30.40 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones_random</nobr> | 12 | 28.80 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>stack_blocks_random</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| **Avg Standard** | 70.3 | 74.43 |  |  |  |  | 70 ±0 | 74.43 ±0.00 |
| **Avg Random** | 63.7 | 71.37 |  |  |  |  | 64 ±0 | 71.37 ±0.00 |

## sparse (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> |  |  |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 92 | 92.70 |  |  |  |  |  |  |
| <nobr>build_tower</nobr> | 94 | 95.40 |  |  |  |  |  |  |
| <nobr>classify_objects</nobr> | 88 | 91.80 |  |  |  |  |  |  |
| <nobr>classify_objects_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>cover_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>deposit_coin</nobr> | 88 | 90.40 |  |  |  |  |  |  |
| <nobr>fasten_screws</nobr> | 0 | 44.60 |  |  |  |  |  |  |
| <nobr>fill_egg_holder</nobr> | 0 | 10.00 |  |  |  |  |  |  |
| <nobr>fill_pen_holder</nobr> | 36 | 68.60 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 84 | 86.40 |  |  |  |  |  |  |
| <nobr>general_pickup</nobr> |  |  |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 62 | 74.20 |  |  |  |  |  |  |
| <nobr>imitate_sorting_sequence</nobr> | 84 | 91.60 |  |  |  |  |  |  |
| <nobr>insert_key</nobr> | 42 | 50.70 |  |  |  |  |  |  |
| <nobr>insert_tubes</nobr> | 94 | 96.40 |  |  |  |  |  |  |
| <nobr>make_kong</nobr> | 84 | 84.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 60 | 73.50 |  |  |  |  |  |  |
| <nobr>match_and_pick_from_conveyor</nobr> | 94 | 94.00 |  |  |  |  |  |  |
| <nobr>organize_table</nobr> | 50 | 85.50 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 18 | 45.50 |  |  |  |  |  |  |
| <nobr>pick_from_conveyor_by_image</nobr> |  |  |  |  |  |  |  |  |
| <nobr>play_Xylophone</nobr> | 2 | 2.00 |  |  |  |  |  |  |
| <nobr>play_stacking_toy</nobr> | 76 | 88.80 |  |  |  |  |  |  |
| <nobr>play_tic_tac_toe</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>plug_in_charger</nobr> | 84 | 84.00 |  |  |  |  |  |  |
| <nobr>pour_balls_into_vase</nobr> | 76 | 76.00 |  |  |  |  |  |  |
| <nobr>pour_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 68 | 68.00 |  |  |  |  |  |  |
| <nobr>press_by_number</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>put_bottles_into_dustbin</nobr> | 72 | 82.90 |  |  |  |  |  |  |
| <nobr>solve_equation</nobr> |  |  |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 94 | 94.00 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>stack_blocks_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>stack_bowls</nobr> | 94 | 94.90 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 16 | 29.60 |  |  |  |  |  |  |
| <nobr>store_tools_in_toolbox</nobr> |  |  |  |  |  |  |  |  |
| <nobr>swap_T</nobr> | 92 | 92.00 |  |  |  |  |  |  |
| <nobr>swap_blocks</nobr> | 94 | 94.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 16 | 16.00 |  |  |  |  |  |  |
| **Avg (per seed)** | 69.2 | 76.40 |  |  |  |  | 69 ±0 | 76.40 ±0.00 |

