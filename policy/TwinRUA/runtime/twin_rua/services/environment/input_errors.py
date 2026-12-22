"""Distinguish intentional caller-input validation errors from internal ValueErrors."""

from .contracts import RequestRejected


class InputRejected(RequestRejected):
    """Caller-input validation error (inherits RequestRejected and ValueError)."""
