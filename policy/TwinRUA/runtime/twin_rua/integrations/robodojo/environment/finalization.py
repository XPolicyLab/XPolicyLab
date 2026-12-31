"""Terminal checks for a standalone RoboDojo environment."""


def finish_policy(output, reason, status):
    return reason, status is not None or reason in {"give_up", "max_turns", "wall_time_limit"}
