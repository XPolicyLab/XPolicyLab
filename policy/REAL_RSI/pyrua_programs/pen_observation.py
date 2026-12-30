def public_obs(obs):
    state = obs['state']
    status = (obs.get('additional_info') or {}).get('pyrualean') or {}
    return dict(vision={k: {'color': obs['vision'][k]['color']}
                        for k in ('cam_head','cam_left_wrist','cam_right_wrist')},
                state={arm+suffix:state[arm+suffix] for arm in ('left','right')
                       for suffix in ('_arm_joint_state','_ee_joint_state','_ee_pose')},
                instruction=obs.get('instruction'),
                additional_info={'pyrualean':{k:status[k] for k in
                                 ('step','step_limit','pictures_behind') if k in status}})
