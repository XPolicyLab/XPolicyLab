# REAL-RSI on RoboDojo: eval seed 0

RoboDojo's own summary (`bash scripts/robodojo.sh summarize`) of the `REAL_RSI` policy (REAL-RSI). Evaluated like the submitted agent: 52 task
configurations at their native episode counts, eval seed 0 (2,025 episodes), one official `robodojo.sh eval` process per
task name, RoboDojo `main` `cb2a37d`, default RGB-only observation. 

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| REAL_RSI | 33.3% † (42/126) | 57.50 ±0.00 | 62.26 ±0.00 | 94.50 ±0.00 | 95.31 ±0.00 | 84.25 ±0.00 | 91.17 ±0.00 | 93.67 ±0.00 | 94.05 ±0.00 | 81.50 ±0.00 | 86.26 ±0.00 | 82.28 ±0.00 | 85.81 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| REAL_RSI | 59.67 ±0.00 | 65.00 ±0.00 | 55.33 ±0.00 | 59.52 ±0.00 | -4.33 | -5.48 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### REAL_RSI

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 96 | 96.60 |  |  |  |  |  |  |
| <nobr>stack_bowls_random</nobr> | 88 | 89.80 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>push_T_random</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 56 | 72.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box_random</nobr> | 36 | 58.00 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 84 | 87.20 |  |  |  |  |  |  |
| <nobr>fold_clothes_random</nobr> | 88 | 90.40 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 16 | 36.60 |  |  |  |  |  |  |
| <nobr>hang_mugs_random</nobr> | 0 | 12.40 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 12 | 12.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks_random</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 76 | 76.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup_random</nobr> | 84 | 84.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 24 | 42.00 |  |  |  |  |  |  |
| <nobr>make_toast_random</nobr> | 24 | 30.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 80 | 84.20 |  |  |  |  |  |  |
| <nobr>arrange_largest_number_random</nobr> | 80 | 84.80 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 76 | 76.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 64 | 64.00 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 0 | 0.80 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones_random</nobr> | 0 | 0.80 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 96 | 96.60 |  |  |  |  |  |  |
| <nobr>stack_blocks_random</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| **Avg Standard** | 59.7 | 65.00 |  |  |  |  | 60 ±0 | 65.00 ±0.00 |
| **Avg Random** | 55.3 | 59.52 |  |  |  |  | 55 ±0 | 59.52 ±0.00 |

## PyRUA_RSI

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 98 | 98.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 80 | 84.50 |  |  |  |  |  |  |
| <nobr>build_tower</nobr> | 92 | 92.80 |  |  |  |  |  |  |
| <nobr>classify_objects</nobr> | 98 | 98.80 |  |  |  |  |  |  |
| <nobr>classify_objects_by_language</nobr> | 86 | 89.60 |  |  |  |  |  |  |
| <nobr>cover_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>deposit_coin</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>fasten_screws</nobr> | 96 | 98.00 |  |  |  |  |  |  |
| <nobr>fill_egg_holder</nobr> | 58 | 73.10 |  |  |  |  |  |  |
| <nobr>fill_pen_holder</nobr> | 60 | 74.70 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 86 | 88.80 |  |  |  |  |  |  |
| <nobr>general_pickup</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 8 | 24.50 |  |  |  |  |  |  |
| <nobr>imitate_sorting_sequence</nobr> | 84 | 86.30 |  |  |  |  |  |  |
| <nobr>insert_key</nobr> | 86 | 88.10 |  |  |  |  |  |  |
| <nobr>insert_tubes</nobr> | 96 | 97.60 |  |  |  |  |  |  |
| <nobr>make_kong</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 24 | 36.00 |  |  |  |  |  |  |
| <nobr>match_and_pick_from_conveyor</nobr> | 78 | 78.00 |  |  |  |  |  |  |
| <nobr>organize_table</nobr> | 72 | 92.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 46 | 65.00 |  |  |  |  |  |  |
| <nobr>pick_from_conveyor_by_image</nobr> | 28 | 28.00 |  |  |  |  |  |  |
| <nobr>play_Xylophone</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>play_stacking_toy</nobr> | 96 | 98.40 |  |  |  |  |  |  |
| <nobr>play_tic_tac_toe</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>plug_in_charger</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>pour_balls_into_vase</nobr> | 94 | 94.00 |  |  |  |  |  |  |
| <nobr>pour_by_language</nobr> | 98 | 98.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 80 | 80.00 |  |  |  |  |  |  |
| <nobr>press_by_number</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>put_bottles_into_dustbin</nobr> | 94 | 96.40 |  |  |  |  |  |  |
| <nobr>solve_equation</nobr> | 98 | 98.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 70 | 70.00 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 98 | 98.30 |  |  |  |  |  |  |
| <nobr>stack_blocks_by_language</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>stack_bowls</nobr> | 92 | 93.20 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 0 | 0.80 |  |  |  |  |  |  |
| <nobr>store_tools_in_toolbox</nobr> | 48 | 82.50 |  |  |  |  |  |  |
| <nobr>swap_T</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>swap_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 6 | 6.00 |  |  |  |  |  |  |
| **Avg (per seed)** | 79.4 | 83.18 |  |  |  |  | 79 ±0 | 83.18 ±0.00 |