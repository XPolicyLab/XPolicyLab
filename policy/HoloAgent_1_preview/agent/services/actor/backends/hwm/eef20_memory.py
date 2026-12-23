"""Visual history contract for the paired RoboDojo EEF20 checkpoint."""

HISTORY_FRAMES = 20
SOURCE_FPS = 25
HISTORY_FPS = 1


def memory_contract():
    return dict(enabled=True, camera_key='video.cam_high', num_history_frames=HISTORY_FRAMES,
                source_fps=SOURCE_FPS, history_fps=HISTORY_FPS, image_size=[320, 256],
                image_preprocessing='aspect_pad_resize_v1', allow_source_fps_mismatch=False,
                use_all_history_frames=False)


def checkpoint_memory_contract(camera_key: object, *, use_all_history_frames: object) -> dict:
    contract = memory_contract()
    if camera_key == 'main':
        return {**contract, 'camera_key': 'main', 'source_fps': 30,
                'allow_source_fps_mismatch': True, 'use_all_history_frames': True}
    if camera_key != contract['camera_key']:
        raise ValueError(f'Unsupported EEF20 head memory camera_key: {camera_key!r}')
    if use_all_history_frames is True:
        return {**contract, 'allow_source_fps_mismatch': True, 'use_all_history_frames': True}
    return contract
