import json
from contextlib import nullcontext
import os
from pathlib import Path
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .real_rsi_assets import model_path

PROGRAM_DIR = Path(__file__).resolve().parent / "pyrua_programs"
ARM_DIM, EE_DIM = [6, 6], [1, 1]
DEFAULTS = dict(robot='robodojo_xpl_rgb', primitives='no-vla', runtime='openai', model='offline-program',
                max_turns=100, budget_s=5400.0, images='on-demand', feedback='pure', poll_s=20.0, wrap_up_s=30.0,
                result_dir='./pyrua_results', openai_options={})

_LOCK = threading.Lock()
_STATE = {'program': None, 'conversation': -1, 'replies': 0}
_SERVER = None

def read_program(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'no PyRUA program at {path}')
    return path.read_text()

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        messages = body.get('messages') or []
        state = getattr(self.server, "episode_state", _STATE)
        with _LOCK:
            if not any(m.get('role') == 'assistant' for m in messages):
                state['conversation'] += 1
                state['replies'] = 0
            conversation, reply, program = state['conversation'], state['replies'], state['program']
            state['replies'] += 1
        survey = getattr(self.server, "number_survey", None)
        if survey and reply == 0:
            name, arguments = 'python', {'code': (
                'for arm, x in (("right", 0.24), ("left", -0.24)):\n'
                '    robo.move_to([x, -0.22, 1.11], arm=arm, pitch=60., yaw=0., roll=0.)')}
        elif survey and reply == 1:
            from .pyrua_programs.number_astra import survey_code
            if survey[-1] == 'arrange_largest_number_random':
                self.server.number_row = {}
                prelude = survey_code(*survey, row_state=self.server.number_row)
            else:
                prelude = survey_code(*survey)
            name, arguments = 'python', {'code': prelude + read_program(program)}
        elif survey and reply == 2 and getattr(self.server, 'number_row', None) and any(
                m.get('role') == 'tool' and 'NUMBER_ROW_REVIEW' in str(m.get('content','')) for m in messages):
            from .pyrua_programs.number_astra import read_pad_row, read_loose_digits
            bridge, _, out, _ = survey
            row = self.server.number_row
            camera = bridge.get_obs()['vision']['cam_head']
            poses = read_pad_row(camera,row['pads'],row['plane'],out,row['references'])
            missing = any(m.get('role') == 'tool' and 'NUMBER_MISSING_ON_TABLE' in str(m.get('content','')) for m in messages)
            loose = read_loose_digits(camera,row,out) if missing else []
            name, arguments = 'python', {'code': f'finish_number({poses!r}, {loose!r})'}
        elif reply == 1 and hasattr(self.server, 'organize_stand') and any(
                m.get('role') == 'tool' and 'ORGANIZE_STAND_UNSEEN' in str(m.get('content', ''))
                for m in messages):
            from .pyrua_programs.organize_stand import choose_pixel
            bridge, out = self.server.organize_stand
            mark = choose_pixel(bridge.get_obs()['vision']['cam_head']['color'], out)
            if mark:
                name, arguments = 'python', {'code': f'ONLINE_STAND_PIXEL = {mark!r}\n' + read_program(program)}
            else:
                name, arguments = 'finish', {'status': 'failure', 'summary': 'display pad unseen'}
        elif reply == 1 and hasattr(self.server, 'photo_recovery'):
            from .pyrua_programs.photo_recovery import recovery_step
            step = recovery_step(messages, self.server.photo_recovery)
            if step is None:
                name, arguments = 'finish', {'status': 'success', 'summary': 'offline program finished'}
            else:
                name, arguments = 'python', {'code': f'finish_photo_recovery({step})'}
        elif reply == 0 and program:
            name, arguments = 'python', {'code': getattr(self.server, 'prelude', '') + read_program(program)}
        elif (getattr(self.server,'equation_dir',None) is not None and reply == 1
              and messages[-1].get('role') == 'tool'
              and 'EQUATION_RGB_REVIEW' in json.loads(messages[-1]['content']).get('stdout','').splitlines()):
            from .pyrua_programs.equation_astra import review
            name, arguments = 'python', {'code': f'advance({review(self.server.equation_dir)!r})'}
        elif (getattr(self.server, 'equation_dir', None) is not None and reply <= 4
              and messages[-1].get('role') == 'tool'
              and 'EQUATION_GRIP_REVIEW ' in json.loads(messages[-1]['content']).get('stdout','')):
            from .pyrua_programs.equation_astra import choose_recovery
            lines = json.loads(messages[-1]['content'])['stdout'].splitlines()
            request = next(line for line in reversed(lines) if line.startswith('EQUATION_GRIP_REVIEW '))
            action = choose_recovery(self.server.equation_dir, request)
            name, arguments = 'python', {'code': f'advance({action!r})'}
        elif getattr(self.server, 'ttt_rgb_dir', None) is not None:
            from .pyrua_programs.tic_tac_toe_astra import repair_request, locate_ring
            request = repair_request(messages)
            if request:
                point = locate_ring(self.server.ttt_rgb_dir, request)
                name, arguments = 'python', {'code': f'advance({point!r})'}
            else:
                name, arguments = 'finish', {'status': 'success', 'summary': 'board program returned'}
        else:
            name, arguments = 'finish', {'status': 'success', 'summary': 'offline program finished'}
        message = {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': f'call_{conversation}_{reply}', 'type': 'function',
             'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
        data = json.dumps({'id': f'offline-{conversation}-{reply}', 'object': 'chat.completion',
                           'created': int(time.time()), 'model': body.get('model'),
                           'choices': [{'index': 0, 'message': message, 'finish_reason': 'tool_calls'}],
                           'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

def start_endpoint():
    global _SERVER
    with _LOCK:
        if _SERVER is None:
            _SERVER = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
            threading.Thread(target=_SERVER.serve_forever, name='pyrua-programs', daemon=True).start()
        return f'http://127.0.0.1:{_SERVER.server_address[1]}/v1'

class PyruaEngine:
    def __init__(self, model_cfg, task, program):
        from XPolicyLab.utils.process_data import get_robot_action_dim_info
        from pyrualean.hosts.xpolicylab_bridge import Bridge

        dims = get_robot_action_dim_info(model_cfg['env_cfg_type'])
        if list(dims['arm_dim']) != ARM_DIM or list(dims['ee_dim']) != EE_DIM:
            raise ValueError(f"PyRUA programs drive two six-joint arms with one gripper joint each; "
                             f"{model_cfg['env_cfg_type']} has {dims['arm_dim']} / {dims['ee_dim']}")
        read_program(program)
        self.task, self.program = task, Path(program)
        self.cfg = dict(DEFAULTS, **(model_cfg.get('pyrua') or {}))
        if task in ('fasten_screws', 'imitate_sorting_sequence', 'hang_mugs', 'hang_mugs_random', 'make_toast', 'make_toast_random'):
            self.cfg.update(robot='robodojo_xpl_rgb', feedback='pure')
        self.env_cfg_type = model_cfg['env_cfg_type']
        self.gpu = model_cfg.get('gpu_id')
        self.poll_s, self.wrap_up_s = float(self.cfg['poll_s']), float(self.cfg['wrap_up_s'])
        self.result_dir = Path(os.environ.get('PYRUALEAN_RESULT_DIR') or self.cfg['result_dir']).resolve()
        os.environ.setdefault('SAM3_CHECKPOINT_PATH', model_path('facebook__sam3/sam3.pt'))
        os.environ['OPENAI_BASE_URL'] = start_endpoint()
        os.environ.setdefault('OPENAI_API_KEY', 'offline')
        for var in ('PYRUALEAN_BASE_URL', 'PYRUALEAN_API_KEY_ENV'):
            os.environ.pop(var, None)
        self._bridge_cls = Bridge
        self.bridge = Bridge(poll_s=self.poll_s)
        self.episode = None
        self.episodes = 0

    def reset(self):
        self.bridge.abandon()
        self.bridge = self._bridge_cls(poll_s=self.poll_s)
        self.episode = None
        self.bridge.reset()

    def update_obs(self, obs):
        first = self.episode is None
        if self.task in ('insert_tubes', 'imitate_sorting_sequence', 'fasten_screws'):
            from .pyrua_programs.tube_observation import tube_observation
            obs = tube_observation(obs, (obs.get('additional_info') or {}).get('pyrualean') or {})
        elif self.task in ('solve_equation', 'play_tic_tac_toe', 'pack_objects_into_box', 'pack_objects_into_box_random', 'play_Xylophone', 'hang_mugs', 'hang_mugs_random', 'deposit_coin', 'pour_balls_into_vase', 'fill_egg_holder', 'build_tower', 'pour_by_language', 'make_toast', 'make_toast_random', 'swap_T', 'push_T', 'push_T_random', 'plug_in_charger', 'store_tools_in_toolbox', 'play_stacking_toy', 'sweep_blocks', 'sweep_blocks_random', 'pick_from_conveyor_by_image', 'match_and_pick_from_conveyor', 'arrange_largest_number', 'arrange_largest_number_random'):
            from .pyrua_programs.conveyor_astra import public_observation
            obs = public_observation(obs, rgb_only=self.task in ('make_toast', 'make_toast_random'))
        if self.task in ('solve_equation', 'play_tic_tac_toe', 'pack_objects_into_box', 'pack_objects_into_box_random', 'play_Xylophone', 'deposit_coin', 'hang_mugs', 'hang_mugs_random'):
            obs['vision'] = {name: {'color': cam['color']} for name, cam in obs['vision'].items()}
        if first and self.task in ('make_toast', 'make_toast_random') and obs['vision'].get('cam_head', {}).get('color') is None:
            raise ValueError('Toast initialization requires the first public head RGB frame')
        if self.task == "fill_pen_holder":
            from .pyrua_programs.pen_runtime import calibrated_obs
            obs = calibrated_obs(obs)
        self.bridge.update_obs(obs)
        if first:
            self.episodes += 1
            head = obs['vision']['cam_head']['color'] if self.task in ('organize_table', 'solve_equation', 'play_tic_tac_toe', 'pack_objects_into_box', 'pack_objects_into_box_random', 'imitate_sorting_sequence', 'play_Xylophone', 'insert_tubes', 'fasten_screws', 'hang_mugs', 'hang_mugs_random', 'deposit_coin', 'pour_balls_into_vase', 'fill_egg_holder', 'build_tower', 'pour_by_language', 'make_toast', 'make_toast_random', 'swap_T', 'push_T', 'push_T_random', 'plug_in_charger', 'store_tools_in_toolbox', 'play_stacking_toy', 'sweep_blocks', 'sweep_blocks_random', 'match_and_pick_from_conveyor', 'pick_from_conveyor_by_image') else None
            if self.task in ("arrange_largest_number", "arrange_largest_number_random"):
                head = obs["vision"]["cam_head"]
            self.episode = threading.Thread(target=self._play, args=(self.bridge, self.episodes, head),
                                            name='pyrua-episode', daemon=True)
            self.episode.start()

    def get_action(self):
        return self.bridge.get_action()

    def on_trial_end(self, result=None):
        self.bridge.episode_end(None if self.task in ('make_toast', 'make_toast_random', 'imitate_sorting_sequence', 'play_Xylophone', 'insert_tubes', 'fasten_screws', 'hang_mugs', 'hang_mugs_random') else result)
        episode = self.episode
        if episode is not None and episode is not threading.current_thread():
            episode.join(self.wrap_up_s)
        return True

    def _play(self, bridge, count, head_frame=None):
        from pyrualean.hosts import xpolicylab_robodojo as host
        from pyrualean.play import play_episode

        task = self.task
        cell = host.Cell(suite=self.env_cfg_type, task=task, seed=0,
                         cuda_device=int(self.gpu) if self.gpu not in (None, '') else None)
        if head_frame is None:
            with _LOCK:
                _STATE['program'] = self.program
        out = self.result_dir / f"{task}_{time.strftime('%Y%m%d_%H%M%S')}_{count}"
        c = self.cfg
        collision_surface = nullcontext()
        episode_server = None
        base_url = None
        motion = ExitStack()
        try:
            if task == "fill_pen_holder":
                from .pyrua_programs.pen_runtime import calibration
                motion.enter_context(calibration(bridge.get_obs()["state"], out))
            if head_frame is not None:
                if task == 'organize_table':
                    prelude = 'ONLINE_STAND_PIXEL = None\n'
                elif task in ('pack_objects_into_box', 'pack_objects_into_box_random'):
                    from .pyrua_programs.pack_rgb import pack_calibration
                    fit, bases = motion.enter_context(pack_calibration(bridge.get_obs()['state'], out))
                    prelude = f'PACK = {fit!r}\nBASES = {bases!r}\n'
                elif task == 'solve_equation':
                    from .pyrua_programs.swap_motion import measured_motion
                    rig = json.loads((PROGRAM_DIR/'equation_rig.json').read_text())
                    fit = json.loads((PROGRAM_DIR/'equation_fit.json').read_text())
                    motion.enter_context(measured_motion(bridge.get_obs()['state'], fit['disc_table']))
                    prelude = f'RIG = {rig!r}\nFIT = {fit!r}\n'
                elif task == 'play_tic_tac_toe':
                    from .pyrua_programs.swap_motion import measured_motion
                    rig = json.loads((PROGRAM_DIR / 'laptop_rgb_calibration.json').read_text())
                    fit = json.loads((PROGRAM_DIR / 'tic_tac_toe_geometry.json').read_text())
                    bases = motion.enter_context(measured_motion(bridge.get_obs()['state'], fit['table_z']))
                    base_x = {arm: matrix[0][3] for arm, matrix in bases.items()}
                    prelude = f'RIG = {rig["cameras"]!r}\nFIT = {fit!r}\nBASE_X = {base_x!r}\n'
                elif task in ('hang_mugs', 'hang_mugs_random'):
                    from .pyrua_programs.hang_mugs_perception import prepare_mug_episode
                    prelude = prepare_mug_episode(motion, bridge, head_frame, out)
                elif task == 'imitate_sorting_sequence':
                    from .pyrua_programs.episode_table import episode_table
                    from .pyrua_programs.hang_mugs_perception import calibrated_sight
                    from .pyrua_programs.swap_astra import image_points
                    fit = json.loads((PROGRAM_DIR / 'sorting_geometry.json').read_text())
                    bases = motion.enter_context(episode_table(
                        bridge.get_obs()['state'], fit['table'], 'src/imitate_sorting_rgb_fit.json', out))
                    calibrated_sight(motion, bridge)
                    prompt = ('Point inside the white body of the demonstration robot arm across the table '
                              'in this {width} by {height} head RGB. Return [[column,row]] or null if unclear.')
                    mark = image_points(head_frame, out, prompt, 'astra_demonstrator.json', counts=(1,))
                    xy = {arm: [m[0][3], m[1][3]] for arm, m in bases.items()}
                    prelude = f'FIT = {fit!r}\nBASES = {xy!r}\nARM_MARK = {mark[0] if mark else None!r}\n'
                elif task == 'fasten_screws':
                    from .pyrua_programs.xylophone_perception import calibrated_views
                    from .pyrua_programs.swap_astra import image_points
                    fit = json.loads((PROGRAM_DIR / 'fasten_screws_geometry.json').read_text())
                    cameras, _ = calibrated_views(motion, bridge.get_obs()['state'], fit['table_z'],
                                                  'src/fasten_screws_rgb_fit.json', out)
                    prompt = ('In this {width} by {height} RGB view mark the centres of any white metal '
                              'nut or bolt on the wood table. Ignore the robot fingers and arms. '
                              'Return visible centres as [[column,row],...] in original pixels, or null '
                              'if absent or unclear. Use no tools.')
                    marks = image_points(head_frame, out, prompt, 'astra_white_parts.json', counts=(1, 2))
                    prelude = f'FIT = {fit!r}\nCAMERAS = {cameras!r}\nWHITE_PIXELS = {marks or []!r}\n'
                elif task == 'insert_tubes':
                    from .pyrua_programs.swap_motion import measured_motion
                    fit = json.loads((PROGRAM_DIR / 'insert_tubes_geometry.json').read_text())
                    cameras = json.loads((PROGRAM_DIR / 'laptop_rgb_calibration.json').read_text())['cameras']
                    bases = motion.enter_context(measured_motion(bridge.get_obs()['state'], fit['table_z']))
                    base_xy = {arm: [m[0][3], m[1][3]] for arm, m in bases.items()}
                    prelude = f'FIT = {fit!r}\nCAMERAS = {cameras!r}\nBASE = {base_xy!r}\n'
                elif task == 'play_Xylophone':
                    from .pyrua_programs.xylophone_perception import prepare_episode
                    prelude = prepare_episode(motion, bridge.get_obs()['state'], head_frame, out)
                elif task == 'deposit_coin':
                    from .pyrua_programs.swap_astra import image_points
                    from .pyrua_programs.swap_motion import measured_motion
                    fit = json.loads((PROGRAM_DIR / 'coin_geometry.json').read_text())
                    bases = motion.enter_context(measured_motion(bridge.get_obs()['state'], fit['table_z']))
                    prompt = ('In this {width} by {height} RGB view point to the small gold coin in its stand '
                              'and the dark insertion slit on the pink piggy bank. Return [[coin_u,coin_v],'
                              '[slit_u,slit_v]] in original pixels or null if unsure. Use no tools.')
                    marks = image_points(head_frame, out, prompt, 'astra_coin.json')
                    base_xy = {arm: [m[0][3], m[1][3]] for arm, m in bases.items()}
                    cameras = json.loads((PROGRAM_DIR / 'laptop_rgb_calibration.json').read_text())['cameras']
                    prelude = f'CAMERAS = {cameras!r}\nFIT = {fit!r}\nMARKS = {marks!r}\nBASE = {base_xy!r}\n'
                elif task == 'pour_balls_into_vase':
                    from .pyrua_programs.swap_astra import image_points
                    prompt = ('In this {width} by {height} robot camera RGB, find the vase receiving the balls. '
                              'Return two points in original pixels [[u,v],[u,v]]: centre of its open mouth, '
                              'then estimated centre of its footprint on the tabletop directly below the mouth '
                              '(inside the silhouette, allow for the partly hidden base). Ignore the yellow cup. '
                              'Return null if unclear. JSON only. Use no tools.')
                    points = image_points(head_frame, out, prompt, 'astra_vase.json')
                    from .pyrua_programs.episode_table import episode_table
                    fit = json.loads((PROGRAM_DIR / 'pour_geometry.json').read_text())
                    motion.enter_context(episode_table(bridge.get_obs()['state'], fit['table'],
                                                       'scripts/geometry_audit/pour_rgb/fit.json', out))
                    prelude = f'POUR_FIT = {fit!r}\nVASE_PIXELS = {points!r}\n'
                elif task == 'fill_egg_holder':
                    from .pyrua_programs.swap_astra import image_points
                    prompt = ('In this {width} by {height} image mark the centre of the basket opening '
                              'on the rim plane and the centre of the four recesses on the white holder. '
                              'Return [[basket_col,basket_row],[holder_col,holder_row]] in original pixels '
                              'or null if unsure. Use no tools.')
                    from .pyrua_programs.episode_table import episode_table
                    marks = image_points(head_frame, out, prompt, 'astra_egg.json')
                    fit = json.loads((PROGRAM_DIR / 'egg_geometry.json').read_text())
                    motion.enter_context(episode_table(bridge.get_obs()['state'], fit['table'] / 1000,
                                                       'archived egg-task stereo RGB table corner', out))
                    prelude = f'FIT_MM = {fit!r}\nASTRA_MARKS = {marks!r}\n'
                elif task == 'build_tower':
                    from .pyrua_programs.episode_table import episode_table
                    from .pyrua_programs.tower_astra import cap_centres
                    fit = json.loads((PROGRAM_DIR / 'tower_geometry.json').read_text())
                    motion.enter_context(episode_table(bridge.get_obs()['state'], fit['table'],
                                                       'scripts/geometry_audit/tower_rgb/fit.json', out))
                    prelude = f'TOWER_FIT = {fit!r}\nASTRA_CAPS = {cap_centres(head_frame, out)!r}\n'
                elif task in ('push_T', 'push_T_random'):
                    from .pyrua_programs.episode_table import episode_table
                    from .pyrua_programs.push_astra import push_centres, push_workspace
                    fit = json.loads((PROGRAM_DIR / 'push_geometry.json').read_text())
                    state = bridge.get_obs()['state']
                    bases = motion.enter_context(episode_table(state, fit['table'], 'src/push_T_rgb_fit.json', out))
                    workspace = push_workspace(state, bases, fit['table'], fit['top'])
                    (out / 'push_workspace.json').write_text(json.dumps(workspace, indent=2))
                    points = push_centres(head_frame, out)
                    prelude = f'PUSH_FIT = {fit!r}\nWORKSPACE = {workspace!r}\nASTRA_CENTRES = {points!r}\n'
                elif task in ('make_toast', 'make_toast_random'):
                    from .pyrua_programs.swap_astra import toast_centres
                    from .pyrua_programs.toast_perception import prepare_toast_observations
                    prepare_toast_observations(motion, bridge, out)
                    if task == "make_toast_random":
                        from .pyrua_programs.toast_wrist_agent import enable_wrist_review
                        enable_wrist_review(motion, out)
                    points = toast_centres(head_frame, out)
                    prelude = f'ASTRA_TOAST, TOAST_RANDOM = {points!r}, {task == "make_toast_random"!r}\n'
                elif task == 'pour_by_language':
                    from .pyrua_programs.swap_astra import image_points
                    from .pyrua_programs.swap_motion import measured_motion
                    geometry = json.loads((PROGRAM_DIR / 'pour_language_geometry.json').read_text())
                    motion.enter_context(measured_motion(bridge.get_obs()['state'], geometry['base']))
                    prompt = ('In this {width} by {height} camera RGB point inside the brown bowl, '
                              'then inside the black bowl. Return [[u,v],[u,v]] in original image pixels '
                              'or null if unsure. Use no tools.')
                    hints = image_points(head_frame, out, prompt, 'astra_pour_language.json')
                    prelude = f'POUR_FIT = {geometry!r}\nASTRA_BOWLS = {hints!r}\n'
                elif task == 'swap_T':
                    from .pyrua_programs.swap_astra import block_centres
                    geometry = json.loads((PROGRAM_DIR / 'swap_geometry.json').read_text())
                    from .pyrua_programs.swap_motion import measured_motion
                    bases = motion.enter_context(measured_motion(bridge.get_obs()['state'], geometry['table_z']))
                    points = block_centres(head_frame, out)
                    (out / 'motion_calibration.json').write_text(json.dumps(
                        {'bases': bases, 'table_z': geometry['table_z'], 'clearance_plane': 'unbounded'}, indent=2))
                    base_xy = {arm: [m[0][3], m[1][3]] for arm, m in bases.items()}
                    prelude = f'SWAP_FIT = {geometry!r}\nASTRA_POINTS = {points!r}\nBASE = {base_xy!r}\n'
                elif task == 'plug_in_charger':
                    from .pyrua_programs.charger_astra import charger_axis
                    geometry = json.loads((PROGRAM_DIR / 'charger_geometry.json').read_text())
                    from .pyrua_programs.episode_table import episode_table
                    motion.enter_context(episode_table(
                        bridge.get_obs()['state'], geometry['table_z'],
                        'scripts/geometry_audit/fit_charger_rgb.py: right wrist/head RGB plane sweep', out))
                    axis = charger_axis(head_frame, out)
                    prelude = f'CHARGER_FIT = {geometry!r}\nASTRA_ENDS = {axis!r}\n'
                elif task == 'play_stacking_toy':
                    from .pyrua_programs.stacking_astra import peg_axis
                    from .pyrua_programs.episode_table import episode_table
                    fit = json.loads((PROGRAM_DIR / 'stacking_geometry.json').read_text())
                    bases = motion.enter_context(episode_table(
                        bridge.get_obs()['state'], fit['table'], 'src/stacking_toy_rgb_fit.json', out))
                    axis = peg_axis(head_frame, out)
                    prelude = f'STACK_FIT = {fit!r}\nASTRA_AXIS = {axis!r}\nARM_BASES = {bases!r}\n'
                elif task == 'store_tools_in_toolbox':
                    from .pyrua_programs.episode_table import episode_table
                    from .pyrua_programs.toolbox_astra import RGB_TABLE_Z, match_beds, recess_centres
                    motion.enter_context(episode_table(
                        bridge.get_obs()['state'], RGB_TABLE_Z,
                        'fit_toolbox_rgb.py: stereo wood matches, median rounded to 5 mm', out))
                    prelude = (f'Z_TAB = {RGB_TABLE_Z!r}\n'
                               f'VISIBLE_BEDS = {match_beds(head_frame, out)!r}\n'
                               f'ASTRA_RECESSES = {recess_centres(head_frame, out)!r}\n')
                elif task == 'pick_from_conveyor_by_image':
                    from .pyrua_programs.episode_table import episode_table
                    from .pyrua_programs.photo_astra import BELT_SURFACE_M, read_photo
                    bases = motion.enter_context(episode_table(
                        bridge.get_obs()['state'], BELT_SURFACE_M, 'src/pick_from_conveyor_rgb_fit.json', out))
                    base_xy = {arm: [m[0][3], m[1][3]] for arm, m in bases.items()}
                    photo_reference = read_photo(head_frame, out)
                    prelude = (f'TABLE = {BELT_SURFACE_M!r}\nBASE_XY = {base_xy!r}\n'
                               f'ASTRA_PHOTO = {photo_reference!r}\n')
                elif task in ('sweep_blocks', 'sweep_blocks_random'):
                    from .pyrua_programs.sweep_astra import pan_landmarks
                    from .pyrua_programs.episode_table import episode_table
                    table = json.loads((PROGRAM_DIR / 'sweep_table.json').read_text())
                    collision_surface = episode_table(bridge.get_obs()['state'], table['table_z_m'],
                                                      'pan_fit.json: median of three wrist stereo pairs', out)
                    prelude = f'ASTRA_PAN_PIXELS = {pan_landmarks(head_frame, out)!r}\n'
                elif task in ('arrange_largest_number', 'arrange_largest_number_random'):
                    from .pyrua_programs.episode_table import episode_table
                    profile = json.loads((PROGRAM_DIR / 'number_rgb_planes.json').read_text())[task]
                    motion.enter_context(episode_table(
                        bridge.get_obs()['state'], profile['table_m'], profile['audit_file'], out))
                    prelude = ''
                else:
                    from .pyrua_programs.conveyor_astra import RGB_SUPPORT_M, reference_phrase
                    from .pyrua_programs.episode_table import episode_table
                    collision_surface = episode_table(bridge.get_obs()['state'], RGB_SUPPORT_M,
                                                      'src/conveyor_rgb_fit.json', out)
                    prelude = f'ASTRA_REFERENCE, BELT = {reference_phrase(head_frame, out)!r}, {RGB_SUPPORT_M!r}\n'
                episode_server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
                episode_server.episode_state = dict(program=self.program, conversation=-1, replies=0)
                if task in ('arrange_largest_number', 'arrange_largest_number_random'):
                    episode_server.number_survey = (bridge, head_frame, out, task)
                if task == 'pick_from_conveyor_by_image':
                    episode_server.photo_recovery = (out, photo_reference, cell.cuda_device)
                if task == 'play_tic_tac_toe':
                    episode_server.ttt_rgb_dir = out
                if task == 'solve_equation':
                    episode_server.equation_dir = out
                if task == 'organize_table':
                    episode_server.organize_stand = (bridge, out)
                episode_server.prelude = prelude
                threading.Thread(target=episode_server.serve_forever, daemon=True).start()
                base_url = f'http://127.0.0.1:{episode_server.server_address[1]}/v1'
            boot_options = {'bridge': bridge}
            if task in ('solve_equation', 'play_tic_tac_toe', 'insert_tubes', 'deposit_coin', 'pour_balls_into_vase', 'build_tower', 'pour_by_language', 'swap_T', 'push_T', 'push_T_random', 'play_stacking_toy'):
                # These programs use RGB contours and Astra for all object localization.
                boot_options['env_only'] = True
            with collision_surface:
                result = play_episode(cell, out, arm='cells', model=str(c['model']), robot=str(c['robot']),
                                      runtime=str(c['runtime']), primitives=str(c['primitives']),
                                      images=str(c['images']), feedback=str(c['feedback']),
                                      max_turns=int(c['max_turns']), budget_s=float(c['budget_s']),
                                      base_url=base_url, api_key_env=None, boot_options=boot_options,
                                      openai_options=dict(c['openai_options'] or {}))
            print(f"[REAL_RSI] {task} episode {count}: status {result.get('status')}  ({out})", flush=True)
        finally:
            motion.close()
            bridge.finish()
            if episode_server is not None:
                episode_server.shutdown()
                episode_server.server_close()
