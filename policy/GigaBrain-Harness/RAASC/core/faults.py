"""Exception types shared across the robot software's modules."""


class BadRequest(ValueError):
    """Arguments that cannot be served; a cell sees a ValueError."""
