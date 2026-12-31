# RoboTwin 2.0 evaluation results

These are self-reported historical simulations on Aloha-AgileX, not organizer-verified scores or full evaluations of this PR. Both models were evaluated on all 50 tasks with 100 accepted episodes per task per split (5,000 episodes per split per model). Both splits used unseen instructions. The two runs used different scene-selection procedures, so treat the results as unpaired.

| Model | Clean | Randomized | Mean SR |
| --- | ---: | ---: | ---: |
| MevoY-WAM-Mutual-0 | 4,315/5,000 (86.30%) | 2,537/5,000 (50.74%) | 68.52% |
| MevoY-WAM-Mux-0 | 4,379/5,000 (87.58%) | 3,396/5,000 (67.92%) | 77.75% |

Mean SR is the arithmetic mean of the Clean and Randomized success rates. Both runs used native end-effector control, generated 32 actions and executed the first 20, with 10 denoising steps and model seed 42. The released Mutual and Mux checkpoints correspond to fine-tuning steps 6,140 and 3,490, respectively. See the [machine-readable results](robotwin_results.json) for checkpoint references and the published evaluator integration baseline. Those revisions describe the public integration, not a claim that the archived runs used this PR or the same scene selection.

## Per-task results

Entries are successes / accepted trials.

| Task | Mutual Clean | Mutual Randomized | Mux Clean | Mux Randomized |
| --- | ---: | ---: | ---: | ---: |
| `adjust_bottle` | 87/100 | 35/100 | 96/100 | 78/100 |
| `beat_block_hammer` | 100/100 | 51/100 | 97/100 | 60/100 |
| `blocks_ranking_rgb` | 92/100 | 27/100 | 81/100 | 47/100 |
| `blocks_ranking_size` | 53/100 | 18/100 | 72/100 | 51/100 |
| `click_alarmclock` | 100/100 | 73/100 | 100/100 | 90/100 |
| `click_bell` | 100/100 | 91/100 | 100/100 | 99/100 |
| `dump_bin_bigbin` | 96/100 | 68/100 | 89/100 | 63/100 |
| `grab_roller` | 100/100 | 57/100 | 100/100 | 97/100 |
| `handover_block` | 90/100 | 42/100 | 92/100 | 51/100 |
| `handover_mic` | 99/100 | 52/100 | 99/100 | 72/100 |
| `hanging_mug` | 33/100 | 7/100 | 32/100 | 14/100 |
| `lift_pot` | 99/100 | 26/100 | 99/100 | 89/100 |
| `move_can_pot` | 87/100 | 20/100 | 89/100 | 36/100 |
| `move_pillbottle_pad` | 99/100 | 47/100 | 99/100 | 57/100 |
| `move_playingcard_away` | 96/100 | 80/100 | 99/100 | 94/100 |
| `move_stapler_pad` | 77/100 | 24/100 | 75/100 | 44/100 |
| `open_laptop` | 71/100 | 41/100 | 73/100 | 57/100 |
| `open_microwave` | 45/100 | 6/100 | 65/100 | 36/100 |
| `pick_diverse_bottles` | 83/100 | 56/100 | 74/100 | 68/100 |
| `pick_dual_bottles` | 100/100 | 86/100 | 98/100 | 87/100 |
| `place_a2b_left` | 80/100 | 40/100 | 85/100 | 43/100 |
| `place_a2b_right` | 79/100 | 52/100 | 82/100 | 47/100 |
| `place_bread_basket` | 88/100 | 83/100 | 90/100 | 88/100 |
| `place_bread_skillet` | 93/100 | 69/100 | 92/100 | 90/100 |
| `place_burger_fries` | 97/100 | 96/100 | 99/100 | 92/100 |
| `place_can_basket` | 32/100 | 4/100 | 27/100 | 23/100 |
| `place_cans_plasticbox` | 99/100 | 99/100 | 98/100 | 98/100 |
| `place_container_plate` | 100/100 | 66/100 | 96/100 | 89/100 |
| `place_dual_shoes` | 95/100 | 7/100 | 97/100 | 25/100 |
| `place_empty_cup` | 100/100 | 59/100 | 100/100 | 75/100 |
| `place_fan` | 92/100 | 46/100 | 97/100 | 66/100 |
| `place_mouse_pad` | 92/100 | 30/100 | 94/100 | 76/100 |
| `place_object_basket` | 76/100 | 48/100 | 76/100 | 66/100 |
| `place_object_scale` | 94/100 | 51/100 | 96/100 | 83/100 |
| `place_object_stand` | 96/100 | 69/100 | 96/100 | 94/100 |
| `place_phone_stand` | 90/100 | 37/100 | 90/100 | 69/100 |
| `place_shoe` | 97/100 | 78/100 | 100/100 | 92/100 |
| `press_stapler` | 53/100 | 54/100 | 44/100 | 68/100 |
| `put_bottles_dustbin` | 85/100 | 53/100 | 94/100 | 38/100 |
| `put_object_cabinet` | 52/100 | 16/100 | 59/100 | 35/100 |
| `rotate_qrcode` | 85/100 | 11/100 | 89/100 | 45/100 |
| `scan_object` | 91/100 | 39/100 | 90/100 | 80/100 |
| `shake_bottle` | 100/100 | 99/100 | 100/100 | 100/100 |
| `shake_bottle_horizontally` | 100/100 | 99/100 | 100/100 | 99/100 |
| `stack_blocks_three` | 97/100 | 29/100 | 99/100 | 75/100 |
| `stack_blocks_two` | 100/100 | 84/100 | 100/100 | 97/100 |
| `stack_bowls_three` | 79/100 | 71/100 | 83/100 | 69/100 |
| `stack_bowls_two` | 98/100 | 65/100 | 95/100 | 79/100 |
| `stamp_seal` | 91/100 | 41/100 | 92/100 | 48/100 |
| `turn_switch` | 77/100 | 35/100 | 90/100 | 57/100 |
