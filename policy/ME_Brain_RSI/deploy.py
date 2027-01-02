"""Central deployment dispatch; task-specific control loops keep their timing."""
import os
from dataclasses import replace

from .core.observation import restrict_public_observation
from .routing import configure


class DecodedEnvironment:
    """Expose only the environment operations used by deployment loops."""

    __slots__ = ('__env', '__public_only')

    def __init__(self, env, *, public_only=False):
        self.__env = env
        self.__public_only = public_only

    @property
    def num_envs(self):
        return self.__env.num_envs

    def is_episode_end(self):
        return self.__env.is_episode_end()

    def take_action(self, *args, **kwargs):
        return self.__env.take_action(*args, **kwargs)

    def take_action_batch(self, *args, **kwargs):
        return self.__env.take_action_batch(*args, **kwargs)

    def get_running_env_idx_list(self):
        return self.__env.get_running_env_idx_list()

    def get_obs(self, *args, **kwargs):
        from XPolicyLab.utils.process_data import decode_obs_images
        observation = self.__env.get_obs(*args, **kwargs)
        if self.__public_only:
            observation = restrict_public_observation(observation)
        return decode_obs_images(observation)

    def get_obs_batch(self, *args, **kwargs):
        from XPolicyLab.utils.process_data import decode_obs_images
        observations = self.__env.get_obs_batch(*args, **kwargs)
        if self.__public_only:
            observations = [restrict_public_observation(observation) for observation in observations]
        return decode_obs_images(observations)


def _run(env, client, batch):
    from .core.runtime import apply, prepare
    info = client.call(func_name='runtime_info')
    config, route = configure(apply(info))
    if route['driver'] == 'vla':
        from . import vla_deploy
        return (vla_deploy.eval_one_episode_batch if batch else vla_deploy.eval_one_episode)(env, client)
    # RoboDojo selects the outer callback from the static deploy.yml.
    # The registered task selects its own protocol inside a single environment.
    if getattr(env, 'num_envs', 1) != 1:
        raise ValueError('This strategy requires one environment per process')
    if 'request_timeout_s' in route:
        # RoboDojo 09bd5f5e constructs WsModelClient before loading this adapter.
        # Update its existing protocol configuration before the first slow call.
        transport = getattr(client, '_client', None)
        settings = getattr(transport, 'config', None)
        if settings is not None and hasattr(settings, 'request_timeout_s'):
            minimum = max(settings.request_timeout_s, route['request_timeout_s'])
            timeout = float(os.environ.get('ROBODOJO_WS_REQUEST_TIMEOUT_S', minimum))
            transport.config = replace(settings, request_timeout_s=timeout)
    config, run = prepare(config, route)
    public_only = route['driver'] == 'generator' or route['canonical_task'] in (
        'pack_objects_into_box', 'pack_objects_into_box_random', 'make_toast',
        'make_toast_random', 'organize_table',
    )
    if route['deploy']:
        from .core.modules import TaskModules
        module = TaskModules(route['canonical_task']).import_module(route['deploy'])
        environment = DecodedEnvironment(env, public_only=public_only)
        return (module.eval_one_episode_batch if route['eval_batch'] else module.eval_one_episode)(environment, client)
    if route['driver'] == 'equation':
        return _batch_loop(env, client)

    def send_observation():
        obs = env.get_obs()
        if public_only:
            obs = restrict_public_observation(obs)
        client.call(func_name='update_obs', obs=obs)

    client.call(func_name='reset')
    while not env.is_episode_end():
        send_observation()
        for action in client.call(func_name='get_action'):
            env.take_action(action)
            if env.is_episode_end():
                break
    if route['driver'] == 'model':
        send_observation()
        client.call(func_name='finish_episode')


def _batch_loop(env, client):
    client.call(func_name='reset')
    while not env.is_episode_end():
        indices = env.get_running_env_idx_list()
        if len(indices) != 1:
            raise ValueError('This batch protocol requires one active environment')
        client.call(func_name='update_obs_batch', obs=env.get_obs_batch(indices))
        chunks = client.call(func_name='get_action_batch', obs=indices)
        if len(chunks) != 1 or not chunks[0]:
            raise ValueError('Invalid action batch')
        for action in chunks[0]:
            env.take_action_batch([action], indices)
            running = set(env.get_running_env_idx_list()) if not env.is_episode_end() else set()
            ended = [i for i in indices if i not in running]
            if ended:
                client.call(func_name='mark_natural_end_batch', obs=ended)
                break


def eval_one_episode(TASK_ENV, model_client):
    return _run(TASK_ENV, model_client, False)


def eval_one_episode_batch(TASK_ENV, model_client):
    return _run(TASK_ENV, model_client, True)
