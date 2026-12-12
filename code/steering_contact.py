"""Optional pre-reset self-contact diagnostics for the one-world T800 steering evaluation."""

import math


def _in_subtree(model, body, root):
    # Same XBODY test as mujoco_warp 3.11 sensor._check_match.
    while body > root:
        body = int(model.body_parentid[body])
    return body == root


def _matched_contacts(model, data, root, world, found):
    """Read the live Warp contact buffer. Do not call forward or use the CPU MjData mirror."""
    n = int(data.nacon.numpy()[0])
    capacity = int(data.naconmax)
    overflow = int(data.overflow.numpy()[world])
    out = dict(nacon=n, capacity=capacity, overflow=overflow, contacts=[])
    if overflow or not 0 <= n <= capacity:
        return dict(out, status="overflow")
    contact = data.contact
    worlds = contact.worldid.numpy()
    types = contact.type.numpy()
    geoms = contact.geom.numpy()
    distances = contact.dist.numpy()
    margins = contact.includemargin.numpy()
    for i in range(n):
        # ContactType.CONSTRAINT is bit 0. Do not threshold distance or efc_address:
        # the original contact sensor does neither.
        if int(worlds[i]) != world or not (int(types[i]) & 1):
            continue
        ids = [int(g) for g in geoms[i]]
        if len(ids) != 2 or any(g < 0 or g >= model.ngeom for g in ids):
            return dict(out, status="invalid_geom", contacts=[])
        bodies = [int(model.geom_bodyid[g]) for g in ids]
        if not all(_in_subtree(model, b, root) for b in bodies):
            continue
        distance, margin = float(distances[i]), float(margins[i])
        if not math.isfinite(distance) or not math.isfinite(margin):
            return dict(out, status="nonfinite", contacts=[])
        out["contacts"].append(dict(
            index=i, geom_ids=ids, geom_names=[model.geom(g).name or None for g in ids],
            body_ids=bodies, body_names=[model.body(b).name for b in bodies],
            distance_m=distance, include_margin_m=margin,
        ))
    if not found or len(out["contacts"]) != found:
        return dict(out, status="count_mismatch", reconstructed=len(out["contacts"]), contacts=[])
    return dict(out, status="matched")


def _snapshot(env):
    terms = env.termination_manager
    if not terms.get_term("self_collision")[0].item():
        return None
    term = terms.get_term_cfg("self_collision")
    sensor = env.scene[term.params["sensor_name"]]
    cfg, reading = sensor.cfg, sensor.data
    if (term.func.__name__ != "illegal_contact" or reading.force_history is not None
            or cfg.fields != ("found",) or cfg.reduce != "none" or cfg.num_slots != 1
            or cfg.secondary_policy == "any"
            or any((side.entity, side.mode, side.pattern) != ("robot", "subtree", "LINK_BASE")
                   for side in (cfg.primary, cfg.secondary))):
        return {"status": "unexpected_sensor"}
    model = env.sim.mj_model
    root = model.body("robot/LINK_BASE").id
    sid = model.sensor(f"{cfg.name}_LINK_BASE_found").id
    if model.sensor_objid[sid] != root or model.sensor_refid[sid] != root:
        return {"status": "unexpected_subtree"}
    found = float(reading.found[0].item())
    result = dict(step=int(env.episode_length_buf[0].item())-1, phase="record_pre_reset",
                  terms=[t for t in terms.active_terms if terms.get_term(t)[0].item()],
                  sensor=cfg.name, subtree="robot/LINK_BASE", criterion="any(found)",
                  force_threshold_n=None, found=found,
                  minimum_base_height_m=float(terms.get_term_cfg("base_too_low").params["minimum_height"]))
    result.update(_matched_contacts(model, env.sim.wp_data, root, 0, found))
    return result


def attach_contact_recorder(env_cfg):
    """Register before building ManagerBasedRlEnv. Read the recorder's snapshot after a done."""
    from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

    class SteeringContact(RecorderTerm):
        snapshot = None

        def record_pre_reset(self, env_ids):
            try:
                if self.snapshot is None and len(env_ids):
                    self.snapshot = _snapshot(self._env)
            except Exception as exc:
                # A diagnostic failure must not interrupt the environment's reset.
                self.snapshot = {"status": "unavailable", "error": type(exc).__name__}

    if not env_cfg.auto_reset or env_cfg.scene.num_envs != 1 or "steering_contact" in env_cfg.recorders:
        raise ValueError("Expected a single auto-reset world and an unused steering_contact recorder")
    env_cfg.recorders["steering_contact"] = RecorderTermCfg(func=SteeringContact)
