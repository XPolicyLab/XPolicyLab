"""Public task facts: names, official instructions, dimensions and demo video locations.

The instructions are public task goals, not reward predicates.
The long-horizon tasks use the same split, holdout episodes and
harness as the Precision tasks; their instructions are the simulator's own
robot_description text and their demo videos are in RoboDojo/task_demo/.
The Generalization tasks come in a standard and a `_random`
variant; development uses the standard variant only, and the `_random` variant is
evaluated with the standard variant's release snapshot.
The Open and Memory tasks use the same harness;
their demo videos are in RoboDojo/task_demo/.
RoboDojo's detailed instruction of a task (its Description and Scoring) reaches development and evaluation
episodes in the observation (obs["extra_info"]["detailed_instruction"]); official_details reads the same text from
the RoboDojo checkout for the sessions that run without a simulator (video analysis, the task brief).
The model's worker imports this module, so it holds no holdout facts: the preregistered holdout episodes are
in mibot_rua/holdout.py and mibot_rua/holdout.json.
"""
from __future__ import annotations

import ast
from pathlib import Path

OFFICIAL_DEMOS = {
    'fasten_screws': 'fasten-screws',
    'plug_in_charger': 'plug-in-charger',
    'insert_tubes': 'insert-tubes',
    'pour_balls_into_vase': 'pour-balls-into-vase',
    'play_Xylophone': 'play-xylophone',
    'deposit_coin': 'deposit-coin',
    'insert_key': 'insert-key',
    'build_tower': 'build-tower',
    'make_toast': 'make-toast',
    'pour_by_language': 'pour-by-language',
    # Long-horizon tasks; the same file names are in RoboDojo/task_demo/.
    'put_bottles_into_dustbin': 'put-bottles-into-dustbin',
    'make_kong': 'make-kong',
    'fill_pen_holder': 'fill-pen-holder',
    'fill_egg_holder': 'fill-egg-holder',
    'play_stacking_toy': 'play-stacking-toy',
    'organize_table': 'organize-table',
    'classify_objects': 'classify-objects',
    'play_tic_tac_toe': 'play-tic-tac-toe',
    # Generalization tasks: the site's video names are the family name with hyphens, plus
    # "-random" for the random variant (push_T is "push-t").
    'make_toast_random': 'make-toast-random',
    'push_T': 'push-t',
    'push_T_random': 'push-t-random',
    'stack_blocks': 'stack-blocks',
    'stack_blocks_random': 'stack-blocks-random',
    'stack_bowls': 'stack-bowls',
    'stack_bowls_random': 'stack-bowls-random',
    'sweep_blocks': 'sweep-blocks',
    'sweep_blocks_random': 'sweep-blocks-random',
    'pack_objects_into_box': 'pack-objects-into-box',
    'pack_objects_into_box_random': 'pack-objects-into-box-random',
    'fold_clothes': 'fold-clothes',
    'fold_clothes_random': 'fold-clothes-random',
    'hang_mugs': 'hang-mugs',
    'hang_mugs_random': 'hang-mugs-random',
    'pour_liquid_into_cup': 'pour-liquid-into-cup',
    'pour_liquid_into_cup_random': 'pour-liquid-into-cup-random',
    'arrange_largest_number': 'arrange-largest-number',
    'arrange_largest_number_random': 'arrange-largest-number-random',
    'sort_nesting_dolls_by_size': 'sort-nesting-dolls-by-size',
    'sort_nesting_dolls_by_size_random': 'sort-nesting-dolls-by-size-random',
    'store_laptop_and_headphones': 'store-laptop-and-headphones',
    'store_laptop_and_headphones_random': 'store-laptop-and-headphones-random',
    # Open and Memory tasks: the site's video names, also in RoboDojo/task_demo/.
    'align_blocks': 'align-blocks',
    'general_pickup': 'general-pickup',
    'solve_equation': 'solve-equation',
    'stack_blocks_by_language': 'stack-blocks-by-language',
    'classify_objects_by_language': 'classify-objects-by-language',
    'pick_from_conveyor_by_image': 'pick-from-conveyor-by-image',
    'store_tools_in_toolbox': 'store-tools-in-toolbox',
    'cover_blocks': 'cover-blocks',
    'match_and_pick_from_conveyor': 'match-and-pick-from-conveyor',
    'swap_blocks': 'swap-blocks',
    'swap_T': 'swap-t',
    'press_by_number': 'press-by-number',
    'imitate_sorting_sequence': 'imitate-sorting-sequence',
}

OFFICIAL_TASK_INSTRUCTIONS = {
    'fasten_screws': 'Screw each nut onto the bolt of the same color.',
    'plug_in_charger': 'Plug the charger into the power strip.',
    'insert_tubes': 'Insert the three tubes into the rack one by one.',
    'pour_balls_into_vase': 'Pour all the balls from the cup into the vase.',
    'play_Xylophone': 'Pick up the mallet and strike all xylophone keys from left to right.',
    'deposit_coin': 'Pick up the coin from the holder and insert it precisely into the coin bank.',
    'insert_key': 'Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.',
    'build_tower': 'Build a tower using the wooden blocks and wooden boards.',
    'make_toast': 'Pick up two slices of bread, place them into the toaster, and press the lever down.',
    # The official instruction names the colors of each layout's bottles and bowls; the episode shows it
    # (the simulator's own instruction), so the shared text keeps the template.
    'pour_by_language': ('Pour the liquid from the first <color> bottle into the first <color> bowl, from the second '
                         '<color> bottle into the second <color> bowl, and from the third <color> bottle into the third '
                         "<color> bowl. Then reset the robot arm. (Each episode's instruction names the colors.)"),
}

PRECISION_TASKS = tuple(OFFICIAL_TASK_INSTRUCTIONS)

# Long-horizon tasks: official instructions as the simulator states them in
# robot_description.json; official step budgets 600-1200 (step_lim).
LONG_HORIZON_TASK_INSTRUCTIONS = {
    'put_bottles_into_dustbin': 'Pick up the bottles and throw them into the dustbin, using handover when needed.',
    'make_kong': 'Wait for the opponent to discard a tile, then declare a kong with the matching tiles.',
    'fill_pen_holder': ('Hold the pen holder with one hand, place all pens into it with the other hand, '
                        'then put it back down.'),
    'fill_egg_holder': 'Place the four eggs from the basket into the egg holder, then close the lid.',
    'play_stacking_toy': 'Place all stacking toy pieces onto the correct pegs.',
    'organize_table': ('Place the alarm clock on the drawer, put the figurine on the stand, place the mouse '
                       'on the mouse pad, and push the keyboard into the frame.'),
    'classify_objects': 'Sort the objects by category into the three baskets.',
    'play_tic_tac_toe': 'Play tic-tac-toe as the first player and fill the board with the opponent.',
}
LONG_HORIZON_TASKS = tuple(LONG_HORIZON_TASK_INSTRUCTIONS)
OFFICIAL_TASK_INSTRUCTIONS.update(LONG_HORIZON_TASK_INSTRUCTIONS)

# Generalization tasks: the simulator's gen_instruction text. Each family has a standard and a
# `_random` variant (other object models and clutter); make_toast, already a Precision-group task here, is the
# standard variant of its family. The instructions of the two variants are the same except for sweep_blocks.
_GENERALIZATION_FAMILIES = {
    'push_T': 'Push the T-shaped block to align it precisely with the gray T-shaped pad.',
    'stack_blocks': 'Stack the three blocks with different textures.',
    'stack_bowls': 'Stack the three bowls together.',
    'sweep_blocks': 'Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks.',
    'pack_objects_into_box': 'Place all the objects into the box with their front sides facing left.',
    'fold_clothes': 'Fold the clothes neatly.',
    'hang_mugs': 'Hang all the mugs on the mug rack.',
    'pour_liquid_into_cup': 'Pour the liquid from the bottle into the cup.',
    'arrange_largest_number': ('Arrange the numbers from left to right to form the largest possible number, and '
                               'place them on the pad.'),
    'sort_nesting_dolls_by_size': ('Arrange the five nesting dolls in a row from left to right, from smallest to '
                                   'largest.'),
    'store_laptop_and_headphones': ('Hang the headphones on the headphone stand, close the laptop, then place it '
                                    'into the vertical laptop stand.'),
}
GENERALIZATION_TASK_INSTRUCTIONS = {}
for _family, _instruction in _GENERALIZATION_FAMILIES.items():
    GENERALIZATION_TASK_INSTRUCTIONS[_family] = _instruction
    GENERALIZATION_TASK_INSTRUCTIONS[_family + '_random'] = _instruction
GENERALIZATION_TASK_INSTRUCTIONS['sweep_blocks_random'] = (
    'Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the objects.')
GENERALIZATION_TASK_INSTRUCTIONS['make_toast_random'] = OFFICIAL_TASK_INSTRUCTIONS['make_toast']
GENERALIZATION_TASKS = tuple(GENERALIZATION_TASK_INSTRUCTIONS)
OFFICIAL_TASK_INSTRUCTIONS.update(GENERALIZATION_TASK_INSTRUCTIONS)
# The standard variant of each `_random` task: development runs on it, and its release snapshot evaluates both.
STANDARD_VARIANT = {task: task[:-len('_random')] for task in GENERALIZATION_TASKS if task.endswith('_random')}
RANDOM_VARIANT = {standard: task for task, standard in STANDARD_VARIANT.items()}

# Open and Memory tasks: the simulator's gen_instruction text. Three of them name
# per-layout words; as for pour_by_language (an Open task registered with the Precision tasks), the episode shows
# the simulator's own instruction and the shared text keeps the template.
OPEN_MEMORY_TASK_INSTRUCTIONS = {
    'align_blocks': ('Use the set square to push the three blocks into a straight, aligned row, then reset the '
                     'robot arm.'),
    'general_pickup': "Pick up the <target> by 10 cm. (Each episode's instruction names the object.)",
    'solve_equation': ('Complete the equation by selecting the correct missing number or operator and placing it on '
                       'the pad, then reset the robot arm.'),
    'stack_blocks_by_language': ('stack the blocks from bottom to top in the order of <color>, <color>, and <color>, '
                                 "then reset the robot arm. (Each episode's instruction names the colors.)"),
    'classify_objects_by_language': ('Put <category> objects into the left basket, <category> objects into the '
                                     'middle basket, and <category> objects into the right basket, then reset the '
                                     "robot arm. (Each episode's instruction names the categories.)"),
    'pick_from_conveyor_by_image': ('Lift the basket more than 8 cm, identify the target object on the conveyor '
                                    'according to the image on the board, pick it up, and place it into the basket.'),
    'store_tools_in_toolbox': 'Place each tool into its matching position in the toolbox, then reset the robot arm.',
    'cover_blocks': ('Cover the blocks from left to right, remember their colors, then uncover them in the order: '
                     'red, green, and blue.'),
    'match_and_pick_from_conveyor': ('Remember the first object on the conveyor, then pick the matching object when '
                                     'it appears again.'),
    'swap_blocks': 'Swap the two blocks using the empty mat, pressing the button after each move.',
    'swap_T': ('Pick up the two T-shaped blocks, swap their positions, and place them back with the correct '
               'orientations.'),
    'press_by_number': ('The robot presses each red button as many times as its card shows, left first, tapping blue '
                        'to confirm each count. After the second confirmation, it returns both arms to their starting '
                        'positions.'),
    'imitate_sorting_sequence': ('Observe the object placement order, remember it, then place the corresponding '
                                 'objects into the basket in the same order.'),
}
OPEN_MEMORY_TASKS = tuple(OPEN_MEMORY_TASK_INSTRUCTIONS)
OFFICIAL_TASK_INSTRUCTIONS.update(OPEN_MEMORY_TASK_INSTRUCTIONS)

# Every task this harness runs.
TASKS = PRECISION_TASKS + LONG_HORIZON_TASKS + GENERALIZATION_TASKS + OPEN_MEMORY_TASKS
# The official benchmark's five dimensions (RoboDojo scripts/internal/summarize_result.py, 726e9aa), for reporting
# an official overall score. The groups above are this harness's registration order and differ: make_toast
# (Generalization) and pour_by_language (Open) are registered with the Precision tasks, and the `_random`
# variants are not in the official table.
OFFICIAL_DIMENSIONS = {
    'Generalization': ('stack_bowls', 'push_T', 'pack_objects_into_box', 'fold_clothes', 'hang_mugs', 'sweep_blocks',
                       'pour_liquid_into_cup', 'make_toast', 'arrange_largest_number', 'sort_nesting_dolls_by_size',
                       'store_laptop_and_headphones', 'stack_blocks'),
    'Precision': ('fasten_screws', 'plug_in_charger', 'insert_tubes', 'pour_balls_into_vase', 'play_Xylophone',
                  'deposit_coin', 'insert_key', 'build_tower'),
    'Long-Horizon': ('put_bottles_into_dustbin', 'fill_pen_holder', 'classify_objects', 'play_tic_tac_toe',
                     'fill_egg_holder', 'organize_table', 'make_kong', 'play_stacking_toy'),
    'Memory': ('cover_blocks', 'match_and_pick_from_conveyor', 'swap_blocks', 'swap_T', 'press_by_number',
               'imitate_sorting_sequence'),
    'Open': ('align_blocks', 'general_pickup', 'stack_blocks_by_language', 'solve_equation',
             'classify_objects_by_language', 'pick_from_conveyor_by_image', 'store_tools_in_toolbox',
             'pour_by_language'),
}
# The Generalization dimension's tasks: its twelve standard tasks (make_toast among them) and their `_random`
# variants.
GENERALIZATION_DIMENSION_TASKS = OFFICIAL_DIMENSIONS['Generalization'] + tuple(
    RANDOM_VARIANT[task] for task in OFFICIAL_DIMENSIONS['Generalization'])


def video_url(task):
    return f'https://robodojo-benchmark.com/doc/videos/tasks/{OFFICIAL_DEMOS[task]}.mp4'


def official_details(repo, task):
    """RoboDojo's detailed instruction of `task` (Description and Scoring), read from the return value of
    gen_detailed_instruction in the task file of the RoboDojo checkout `repo` without importing it; None when the
    checkout has no such static text (RoboDojo before 2026-11-16)."""
    try:
        tree = ast.parse((Path(repo) / 'task' / 'RoboDojo' / 'tasks' / f'{task}.py').read_text(encoding='utf-8'))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'gen_detailed_instruction':
            returns = [item for item in ast.walk(node) if isinstance(item, ast.Return) and item.value is not None]
            try:
                text = ast.literal_eval(returns[0].value) if len(returns) == 1 else None
            except (ValueError, TypeError, SyntaxError):
                return None
            return text.strip() if isinstance(text, str) and text.strip() else None
    return None

