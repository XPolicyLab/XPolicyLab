"""Published rows own separate immutable chains for geometry revisions and observations."""
from __future__ import annotations

import base64
from copy import deepcopy
from typing import Any

import numpy as np

from twin_rua.artifacts.store import ArtifactStore
from twin_rua.services.environment.contracts import RequestRejected

from .orientation import retain_geometry
from .validation import below_floor, uncertain_shape, independent, height_collapse

QUALITY = {"coarse": 0, "weak": 1, "conditional": 2, "fit": 3}

class ObjectAssets:
    def __init__(self, artifacts: ArtifactStore):
        self.artifacts = artifacts

    def _put(self, value: dict[str, Any]) -> str:
        ref = self.artifacts.put_json(value)
        # Publish the scene reference only after its durable dependencies exist.
        if self.artifacts.root is not None:
            self.artifacts.local_path(ref["artifact_id"])
        return ref["artifact_id"]

    def reject(self, row, frame, reasons, version):
        """Archive a rejected proposal without creating or changing an object UID."""
        row = dict(row, floor_below_300mm=bool(row['xyz_m'][2] < .3), support_zero=bool(row.get('support_z_m') == 0))
        if below_floor(frame, row):
            row = {k:v for k,v in row.items() if k not in ('xyz_m','anchor')}
        evidence=self._evidence(dict(row,uid=row.get('uid')),frame,'rejected_candidate',version,{})
        return self._put(dict(kind='rejected_candidate',schema_version=1,uid=row.get('uid'),
                              snapshot_id=frame['sid'],evidence_ref=evidence,reasons=list(reasons)))

    def _read(self, artifact_id: str, uid: str, kind: str) -> dict[str, Any]:
        value = self.artifacts.read_json(artifact_id)
        if value.get("uid") != uid or value.get("kind") != kind:
            raise RequestRejected("Asset reference does not belong to this object and record type.")
        return value

    def _geometry(self, row: dict[str, Any]) -> dict[str, Any]:
        from .projection import parts

        size = np.asarray(row["size_m"], dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
            raise RequestRejected("Object geometry requires three finite positive dimensions.")
        components = [dict(vertices_m=(v * size).tolist(), triangles=f.tolist())
                      for v, f in parts(row["family"])]
        return dict(kind="object_geometry", uid=row["uid"], schema_version=1,
                    frame="object_local", units="m", family=row["family"],
                    size_m=size.tolist(), components=components,
                    quality=row.get("quality", "coarse"), basis=row.get("basis"),
                    rms_px=row.get("pose_rms_px", row.get("rms_px")),
                    support_z_m=row.get("support_z_m"),
                    representation="template_components", observed_complete=False)

    def _evidence(self, row: dict[str, Any], frame: dict[str, Any], event: str,
                  version: int, previous: dict[str, Any]) -> str:
        views = {}
        for name, view in row.get("views", {}).items():
            item = {k: v for k, v in view.items() if k != "png"}
            if view.get("png"):
                ref = self.artifacts.put_bytes(base64.b64decode(view["png"]), "image/png")
                if self.artifacts.root is not None:
                    self.artifacts.local_path(ref["artifact_id"])
                item["mask_artifact_id"] = ref["artifact_id"]
            views[name] = item
        public = frame.get("public", {})
        return self._put(dict(
            kind="object_evidence", schema_version=1, uid=row["uid"],
            parent=previous.get("evidence_ref"), snapshot_id=frame["sid"],
            scene_version=version, state_version=frame.get("state"), native_step=frame.get("step"),
            event=event, views=views, cameras=public.get("cameras", {}),
            rgb=frame.get("rgb_refs", {}),
            estimate={k: deepcopy(row[k]) for k in (
                "label", "family", "xyz_m", "size_m", "quaternion_wxyz", "quality",
                "basis", "rms_px", "pose_rms_px", "support_z_m", "anchor",
                "pose_valid", "pose_rejection", "rejected_pose_rms_px", "admission",
                "support_source", "support_state", "supported_by_uid", "depth_uncertain", "thickness_uncertain", "edge_censored",
                "attachment", "identity_state", "pose_source", "floor_below_300mm", "support_zero") if k in row}))

    def maintain(self, row: dict[str, Any], previous: dict[str, Any] | None,
                 frame: dict[str, Any], event: str, version: int) -> dict[str, Any]:
        """Return a candidate row; the host commits its reference atomically."""
        row = deepcopy(row)
        old = (previous or {}).get("asset", {})
        measured = row.get("measurement_snapshot") == frame["sid"]
        semantic = event in ('identity', 'reconstruction', 'geometry_recovery')
        tracking = event == 'host' and row.get('tracking') in ('refitted', 'uncertain', 'lost')
        if old and not (measured and (semantic or tracking)):
            row["asset"] = deepcopy(old)
            return retain_geometry(row, previous, previous)

        cameras = frame.get('public', {}).get('cameras', {})
        if measured and semantic:
            clipped = 0
            for name, view in row.get('views', {}).items():
                if view.get('box') and (size := cameras.get(name, {}).get('image_size')) is not None:
                    x, y, right, bottom = view['box']
                    clipped += min(x, y, size[1]-1-right, size[0]-1-bottom) <= 2
                    if row['size_m'][2] < .015 and (clipped or min(right-x, bottom-y) < 10) and not row.get('thickness_observed'):
                        row['thickness_uncertain'] = True
            if clipped and len(row['views']) - clipped < 2:
                row['edge_censored'] = True
        collapse = old and semantic and height_collapse(previous, row)
        if collapse:
            row['thickness_uncertain'] = True
        evidence = self._evidence(row, frame, event, version, old) if measured else old.get("evidence_ref")
        asset = dict(old, uid=row["uid"], evidence_ref=evidence,
                     evidence_count=old.get("evidence_count", 0) + int(measured))
        shape = self._geometry(row)
        before = self._read(old["geometry_ref"], row["uid"], "object_geometry") if old else None
        changed = (before is None or shape["family"] != before["family"] or
                   not np.allclose(shape["size_m"], before["size_m"], rtol=1e-4, atol=1e-6))
        has_multiview = bool(row.get('multiview_depth') or independent(cameras, row.get('views', {})))
        supported = (measured and not uncertain_shape(row) and row.get('pose_valid', True)
                     and row.get('admission', {}).get('state') != 'rejected' and has_multiview
                     and shape['quality'] in ('conditional','fit') and shape['rms_px'] is not None and shape['rms_px'] <= 3)
        hollow_multiview = (measured and not collapse and not row.get('edge_censored') and row.get('thickness_uncertain')
                            and row.get('pose_valid', True) and row.get('admission', {}).get('state') != 'rejected'
                            and has_multiview and shape['quality'] in ('conditional', 'fit')
                            and shape['rms_px'] is not None and shape['rms_px'] <= 3)
        gained_mv = bool(row.get('multiview_depth') and not (previous or {}).get('multiview_depth'))
        grade = QUALITY.get(shape['quality'], -1) - QUALITY.get(before['quality'], -1) if before else 0
        refinement = (old.get('status') == 'provisional' and semantic and measured and changed and row.get('pose_valid')
                      and not collapse and row.get('support_source') == 'bearer' and (previous.get('measurement_snapshot') == frame['sid']
                           or row['uid'] in frame.get('track_masks', {})))
        hollow_upgrade = (old.get('status') == 'provisional' and semantic and hollow_multiview and grade >= 0
                          and (changed or grade > 0 or gained_mv))
        accept = (not old or refinement or hollow_upgrade
                  or (semantic and supported and grade >= 0 and (changed or grade > 0 or gained_mv or old.get('status') != 'supported')))
        if accept:
            geometry = self._put(shape)
            revision = old.get("revision", 0) + 1
            record = dict(kind="object_revision", schema_version=1, uid=row["uid"],
                          revision=revision, parent=old.get("revision_ref"), geometry_ref=geometry,
                          evidence_ref=evidence, snapshot_id=frame["sid"], scene_version=version,
                          reason="initial_estimate" if not old else "bearer_refinement" if refinement else "supported_reconstruction",
                          status=("rejected" if row.get('admission', {}).get('state') == 'rejected'
                                  else "supported" if supported else "provisional"))
            asset.update(revision=revision, revision_ref=self._put(record), geometry_ref=geometry,
                         geometry_quality=shape["quality"], status=record["status"], decision=record["reason"])
        else:
            asset["decision"] = "shape_retained" if changed else "pose_or_evidence_update"
            row = retain_geometry(row, before, previous)
        row["asset"] = asset
        return row

    def inspect(self, row: dict[str, Any], limit: int = 5) -> dict[str, Any]:
        if not 0 <= limit <= 20:
            raise RequestRejected("Use asset_history_limit between 0 and 20.")
        asset = row.get("asset")
        if not asset:
            return dict(available=False, reason="legacy_record_without_asset")
        result = dict(deepcopy(asset), available=True)
        result['attachment'] = deepcopy(row.get('attachment'))
        geometry = self._read(asset["geometry_ref"], row["uid"], "object_geometry")
        result["geometry"] = {k: v for k, v in geometry.items() if k != "components"}
        result["geometry"]["component_count"] = len(geometry["components"])
        result["geometry_artifact"] = self.artifacts.describe(asset["geometry_ref"])
        if self.artifacts.root is not None:
            result["geometry_artifact"]["path"] = str(self.artifacts.local_path(asset["geometry_ref"]))
        from .validation import geometry_status
        result['usability'] = geometry_status(row)
        for key, kind, head in (("revisions", "object_revision", "revision_ref"),
                                ("evidence", "object_evidence", "evidence_ref")):
            records, cursor = [], asset.get(head)
            for _ in range(limit):
                if not cursor:
                    break
                value = self._read(cursor, row["uid"], kind)
                records.append(dict(value, artifact_id=cursor))
                cursor = value.get("parent")
            result[key] = records
            result[key + "_remaining_ref"] = cursor
        return result

    def restore(self, row: dict[str, Any], revision: int, reason: str,
                frame: dict[str, Any], version: int) -> dict[str, Any]:
        if not reason.strip():
            raise RequestRejected("Explain why this geometry revision should be restored.")
        asset = row.get("asset")
        if not asset:
            raise RequestRejected("This object has no maintained geometry revisions.")
        cursor = asset["revision_ref"]
        target = None
        while cursor:
            entry = self._read(cursor, row["uid"], "object_revision")
            if entry["revision"] == revision:
                target = entry
                break
            cursor = entry["parent"]
        if target is None:
            raise RequestRejected("Choose a geometry revision from this object's history.")
        geometry = self._read(target["geometry_ref"], row["uid"], "object_geometry")
        record = dict(kind="object_revision", schema_version=1, uid=row["uid"],
                      revision=asset["revision"] + 1, parent=asset["revision_ref"],
                      geometry_ref=target["geometry_ref"], evidence_ref=target["evidence_ref"],
                      snapshot_id=frame["sid"], scene_version=version, reason=reason,
                      restored_from=revision, status="restored_unverified")
        result = deepcopy(row)
        result.update(family=geometry["family"], size_m=geometry["size_m"], quality="weak",
                      tracking="uncertain", pose_valid=False, pose_rejection=["restored_geometry_unverified"],
                      basis="Geometry restored; current pose requires re-observation.")
        result["asset"] = dict(asset, revision=record["revision"], revision_ref=self._put(record),
                               geometry_ref=target["geometry_ref"], geometry_quality=geometry["quality"],
                               status=record["status"], decision="restored")
        return result
