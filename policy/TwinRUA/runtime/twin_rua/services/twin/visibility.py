"""Per-exposure camera evidence, independent of the provenance of a pose."""

def set_visibility(row,names,snapshot,previous=None,step=None):
    names=list(dict.fromkeys(names))
    row.update(visible_cameras=names,visible_count=len(names))
    if names:
        row.update(last_seen_snapshot=snapshot,last_seen_cameras=names,last_seen_step=step)
        if not row.get('unsupported_midair'):
            row['released_unseen']=False
        row['contact_after_sighting']=False
    else:
        previous=previous or {}
        row['last_seen_snapshot']=previous.get('last_seen_snapshot')
        row['last_seen_cameras']=previous.get('last_seen_cameras',[])
        row['last_seen_step']=previous.get('last_seen_step')
        if row.get('tracking')!='lost':row['tracking']='occluded'
    return row

def inferred(row,step=None):
    """Annotate a copy; leave the last measured fit and its evidence intact."""
    result=dict(row,visible_count=0,visible_cameras=[],quality='inferred',uncertain=True)
    if result.get('tracking')!='lost':result['tracking']='occluded'
    if row.get('held_by'):
        basis='Bound object follows the measured '+row['held_by']+' gripper transform; pose is unverified.'
    elif row.get('released_unseen') or row.get('quality')=='release_unverified':
        basis='Last release pose retained; final support and possible sliding are unverified.'
    elif row.get('contact_after_sighting'):
        basis='Last known pose retained after possible contact; displacement is unverified.'
    else:
        basis='Last observed pose retained; no subsequent contact recorded.'
    result['basis']=basis
    result['last_seen_snapshot']=row.get('last_seen_snapshot') or (row.get('source') if row.get('visible_cameras') else None)
    result['last_seen_cameras']=row.get('last_seen_cameras') or row.get('visible_cameras',[])
    last=row.get('last_seen_step')
    if step is not None and last is not None:
        result['steps_since_seen']=max(0,step-last)
    return result

STALE_POSE_NEXT_EVIDENCE='relocate_before_use'

def pose_limitation(row):
    """Name why a compact row's pose lacks support in the current exposure.

    Held rows follow the measured gripper transform under their own attachment
    semantics and are left unchanged.
    """
    if row.get('held_by'):
        return None
    if row.get('tracking')=='lost':
        return 'tracking_lost'
    if row.get('identity_state')=='unresolved':
        return 'identity_unresolved'
    if row.get('quality')=='release_unverified' or row.get('pose_source') in ('release_prediction', 'slip_loss'):
        return 'release_unverified'
    if not row.get('visible_cameras'):
        return 'not_observed'
    if row.get('tracking')=='uncertain' or row.get('pose_valid') is False:
        return 'fit_unverified'
    return None

def label_last_seen(result,raw=None,step=None,hint=True):
    """Evidence only: mark an unsupported pose as last-seen; xyz_m is kept."""
    reason=pose_limitation(result)
    if reason is None:
        return result
    result['pose_valid']=False
    result['pose_limitation']=reason
    if not result.get('visible_cameras'):
        last=(raw or {}).get('last_seen_step')
        if last is None and step is not None and result.get('steps_since_seen') is not None:
            last=step-result['steps_since_seen']
        if last is not None:
            result['last_seen_step']=last
    if hint:result['pose_next_evidence']=STALE_POSE_NEXT_EVIDENCE
    return result
