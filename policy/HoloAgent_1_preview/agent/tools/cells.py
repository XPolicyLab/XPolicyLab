"""The sole planner-visible operation of a cell session."""

PYTHON_CELL = {
    'name': 'python', 'description': 'Run one Python cell in the persistent episode interpreter.',
    'input_schema': {'type': 'object', 'properties': {'code': {'type': 'string'}},
                     'required': ['code'], 'additionalProperties': False},
}
