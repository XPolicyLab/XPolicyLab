"""Versioned language contracts for official RoboDojo bundles."""

MIDTRAIN_MANIFEST = '656d1630e3df851cec02cb1859cdcd2158a051578925b8283ca28f57be309827'
POSTTRAIN_MANIFEST = 'bdcdf33ef80428754e4ae506be0556a25961b4ff9b2d652fbc4770d377482703'
EXTERNAL_SUBTASK = 'external-subtask-v1'


def uses_external_subtask(manifest: str, posttrain_subtask: str) -> bool:
    if posttrain_subtask == 'agent':
        if manifest != POSTTRAIN_MANIFEST:
            raise ValueError('Posttrain agent conditioning requires the verified 37.5k bundle')
        return True
    if posttrain_subtask != 'internal':
        raise ValueError('Expected internal or agent for posttrain subtask source')
    return manifest == MIDTRAIN_MANIFEST
