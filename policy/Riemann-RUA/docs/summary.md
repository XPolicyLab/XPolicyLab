# RoboDojo Evaluation Summary

This document records the Seed-0 full-benchmark RoboDojo evaluation results for **Riemann-RUA-27B** (BF16) running on the compliant pure-RGB **riemann-rua-harness** inference stack.

- **Model**: Single frozen **`Riemann-RUA-27B`** (BF16) checkpoint shared identically across all 42 canonical tasks (54 runnable task configs).
- **Evaluation Scale**: Seed 0 (`Eval_Layout` group 0) — **2,100 episodes** (`42 / 126` seed-task cells; `2,085 / 2,100` valid episodes; `50 / 54` non-zero configs).
- **Inference & Compliance Protocol**: Pure RGB at native `640×480` without downscaling (`min_pixels=65536`, `max_pixels=327680`), `depth=False`, `skills=False`, `ladder=False`, `local_seg=True`, `temperature=0.0`, `max_tokens=24576`, `context_window_tokens=65536`, `images_max=16`, `images_low=12`, `max_turns=80`, `budget_s=1800s`, `tool_choice=required`, `deduplicate_images=True`, `enable_thinking=True`, static system prompt SHA-256 `53d8f65e174e1722...` (see [`docs/riemann_rua_27b_serving.md`](riemann_rua_27b_serving.md)).
- **Overall 5-Dim Average (42 canonical tasks)**: **`52.08%` Strict SR / `61.09` Strict Score** (`52.60%` Valid SR / `61.67` Valid Score on valid episodes).
- **4-Dim Average (w/o Open, 34 tasks)**: **`52.92%` Strict SR / `61.99` Strict Score** (`53.54%` Valid SR / `62.68` Valid Score on valid episodes).

> **Official Verification Note**: Official RoboDojo leaderboard scoring is verified by the RoboDojo Committee through `XPolicyLab` on official public and hidden evaluation layouts.

---

## Overview (by capability dimension)

Progress † marks single-seed evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across completed seeds using strict all-2,100 denominators; 5-Dim average is `52.08%` SR / `61.09` Score (4-Dim w/o Open: `52.92%` SR / `61.99` Score).

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | 4-Dim (w/o Open) SR (%) | 4-Dim (w/o Open) Score | 5-Dim Avg SR (%) | 5-Dim Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Riemann-RUA-27B | 33.3% † (42/126) | 43.17 ±0.00 | 50.52 ±0.00 | 67.00 ±0.00 | 73.88 ±0.00 | 34.50 ±0.00 | 54.72 ±0.00 | 67.00 ±0.00 | 68.82 ±0.00 | 48.75 ±0.00 | 57.52 ±0.00 | 52.92 ±0.00 | 61.99 ±0.00 | 52.08 ±0.00 | 61.09 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Riemann-RUA-27B | 48.67 ±0.00 | 57.67 ±0.00 | 37.67 ±0.00 | 43.38 ±0.00 | -11.00 | -14.28 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### Riemann-RUA-27B

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 64 | 67.60 |  |  |  |  |  |  |
| <nobr>stack_bowls_random</nobr> | 92 | 93.20 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>push_T_random</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 4 | 28.60 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box_random</nobr> | 4 | 4.00 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 84 | 86.40 |  |  |  |  |  |  |
| <nobr>fold_clothes_random</nobr> | 76 | 80.00 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 4 | 6.80 |  |  |  |  |  |  |
| <nobr>hang_mugs_random</nobr> | 16 | 27.60 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 48 | 48.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks_random</nobr> | 8 | 8.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 64 | 64.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup_random</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 64 | 81.00 |  |  |  |  |  |  |
| <nobr>make_toast_random</nobr> | 0 | 20.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 32 | 55.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number_random</nobr> | 52 | 64.60 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 40 | 40.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 16 | 46.40 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones_random</nobr> | 40 | 56.80 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 68 | 72.20 |  |  |  |  |  |  |
| <nobr>stack_blocks_random</nobr> | 68 | 70.40 |  |  |  |  |  |  |
| **Avg Standard** | 48.7 | 57.67 |  |  |  |  | 49 ±0 | 57.67 ±0.00 |
| **Avg Random** | 37.7 | 43.38 |  |  |  |  | 38 ±0 | 43.38 ±0.00 |

## Riemann-RUA-27B (All 42 Canonical Tasks)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 54 | 54.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 42 | 59.80 |  |  |  |  |  |  |
| <nobr>build_tower</nobr> | 90 | 92.60 |  |  |  |  |  |  |
| <nobr>classify_objects</nobr> | 54 | 63.10 |  |  |  |  |  |  |
| <nobr>classify_objects_by_language</nobr> | 62 | 72.40 |  |  |  |  |  |  |
| <nobr>cover_blocks</nobr> | 74 | 81.80 |  |  |  |  |  |  |
| <nobr>deposit_coin</nobr> | 26 | 35.60 |  |  |  |  |  |  |
| <nobr>fasten_screws</nobr> | 50 | 75.00 |  |  |  |  |  |  |
| <nobr>fill_egg_holder</nobr> | 20 | 45.20 |  |  |  |  |  |  |
| <nobr>fill_pen_holder</nobr> | 30 | 52.90 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 80 | 83.20 |  |  |  |  |  |  |
| <nobr>general_pickup</nobr> | 58 | 58.00 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 10 | 17.20 |  |  |  |  |  |  |
| <nobr>imitate_sorting_sequence</nobr> | 64 | 67.10 |  |  |  |  |  |  |
| <nobr>insert_key</nobr> | 18 | 29.40 |  |  |  |  |  |  |
| <nobr>insert_tubes</nobr> | 84 | 90.40 |  |  |  |  |  |  |
| <nobr>make_kong</nobr> | 14 | 14.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 32 | 50.50 |  |  |  |  |  |  |
| <nobr>match_and_pick_from_conveyor</nobr> | 44 | 44.00 |  |  |  |  |  |  |
| <nobr>organize_table</nobr> | 0 | 38.50 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 4 | 16.30 |  |  |  |  |  |  |
| <nobr>pick_from_conveyor_by_image</nobr> | 20 | 20.00 |  |  |  |  |  |  |
| <nobr>play_Xylophone</nobr> | 86 | 86.00 |  |  |  |  |  |  |
| <nobr>play_stacking_toy</nobr> | 84 | 93.60 |  |  |  |  |  |  |
| <nobr>play_tic_tac_toe</nobr> | 64 | 89.00 |  |  |  |  |  |  |
| <nobr>plug_in_charger</nobr> | 98 | 98.00 |  |  |  |  |  |  |
| <nobr>pour_balls_into_vase</nobr> | 84 | 84.00 |  |  |  |  |  |  |
| <nobr>pour_by_language</nobr> | 80 | 80.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 32 | 32.00 |  |  |  |  |  |  |
| <nobr>press_by_number</nobr> | 66 | 66.00 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 96 | 96.00 |  |  |  |  |  |  |
| <nobr>put_bottles_into_dustbin</nobr> | 10 | 41.50 |  |  |  |  |  |  |
| <nobr>solve_equation</nobr> | 10 | 10.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 20 | 20.00 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 68 | 71.30 |  |  |  |  |  |  |
| <nobr>stack_blocks_by_language</nobr> | 96 | 96.80 |  |  |  |  |  |  |
| <nobr>stack_bowls</nobr> | 78 | 80.40 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 28 | 51.60 |  |  |  |  |  |  |
| <nobr>store_tools_in_toolbox</nobr> | 10 | 69.00 |  |  |  |  |  |  |
| <nobr>swap_T</nobr> | 54 | 54.00 |  |  |  |  |  |  |
| <nobr>swap_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 28 | 28.00 |  |  |  |  |  |  |
| **Avg (per seed)** | 50.5 | 59.72 |  |  |  |  | 51 ±0 | 59.72 ±0.00 |
