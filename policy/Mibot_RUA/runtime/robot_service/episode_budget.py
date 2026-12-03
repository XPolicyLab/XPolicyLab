"""Episode step policy; no robot motion or benchmark success logic is changed."""
import numbers


def read_budget(env):
    """The official step budget, read without writing it: the record configure_budget(env, 'benchmark') returns.

    The submission path (mibot_rua/submission.py) serves the robot inside RoboDojo's own evaluator, where step_lim stays
    exactly as the task set it; no other budget mode exists there."""
    limit = env.step_lim
    if isinstance(limit, bool) or not isinstance(limit, numbers.Integral) or limit <= 0:
        raise ValueError(f'the official step_lim must be a positive whole number, not {limit!r}')
    limit = int(limit)
    return {'budget_mode': 'benchmark', 'benchmark_compatible': True, 'benchmark_step_limit': limit,
            'step_limit': limit, 'step_limit_multiplier': 1.0}


def configure_budget(env, mode, exploration_step_limit=None):
    if mode not in ('exploration', 'benchmark'):
        raise ValueError('budget mode must be exploration or benchmark')
    if exploration_step_limit is not None:
        if mode != 'exploration' or type(exploration_step_limit) is not int or exploration_step_limit <= 0:
            raise ValueError('exploration step limit must be positive and used only in exploration mode')
    original = int(env.step_lim)
    # RoboDojo compares its monotonically increasing counter with step_lim.
    # Infinity disables that comparison without resetting time or observations.
    actual = exploration_step_limit if mode == 'exploration' else original
    env.step_lim = float('inf') if actual is None else actual
    return {'budget_mode': mode, 'benchmark_compatible': mode == 'benchmark',
            'benchmark_step_limit': original,
            'step_limit': actual,
            'step_limit_multiplier': None if actual is None else actual / original}


def budget_observation(policy, steps):
    limit = policy['step_limit']
    return {**policy, 'physical_steps_remaining': None if limit is None else max(0, limit - int(steps))}

