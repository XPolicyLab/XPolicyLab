"""Current expert checkpoint schema and strict runtime format checks."""

SCHEMA_VERSION = 2
ACTION_FORMAT = 'xx_wam_mem_wan21_action_expert_v2'
GROUNDING_FORMAT = 'xx_wam_mem_wan21_action_grounding_v2'
ACTION_INIT_FORMAT = 'xx_wam_mem_wan21_action_expert_init_v2'
JOINT_FORMAT = 'xx_wam_mem_wan21_joint_v2'
BUNDLE_FORMAT = 'xx_wam_mem-robodojo-bundle-v2'


def require_format(payload, expected):
    if not isinstance(payload, dict) or payload.get('format') != expected:
        raise ValueError(f'Expected {expected}; this runtime only accepts the current checkpoint schema.')
    return payload


def action_config(payload):
    require_format(payload, ACTION_FORMAT)
    return payload['resolved_config']
