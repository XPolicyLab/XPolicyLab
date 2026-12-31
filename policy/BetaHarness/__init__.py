"""The client imports deploy without needing a policy installation."""
from .deploy import eval_one_episode, eval_one_episode_batch

__all__ = ["Model", "eval_one_episode", "eval_one_episode_batch"]


def __getattr__(name):
    if name == "Model":
        from .model import Model
        return Model
    raise AttributeError(name)
