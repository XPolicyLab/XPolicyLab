"""Exposure-scoped Codex MCP functions. Independent edits are order invariant."""
import math
import threading
from .refine import BOX, polygon_mask, region, zoom_segment, zoom_overlay_png
from copy import deepcopy
from jsonschema import Draft202012Validator
from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.tools.toolkit import ImageAttachment,ToolSpec,ToolOutput,schema,bind_tools
from twin_rua.execution import ExecutionResult

TEXT={'type':'string','minLength':1}
NUM={'type':'number'}
PIX={'type':'array','items':{'type':'integer','minimum':0},'minItems':2,'maxItems':2}
VIEWS={'type':'object','minProperties':1,'additionalProperties':{'type':'array','minItems':3,'maxItems':128,'items':PIX}}
SIZE={'type':'array','items':{'type':'number','exclusiveMinimum':0},'minItems':3,'maxItems':3}
FAMILIES=['box','axial','cylinder','frustum','ellipsoid','bar_union','tray','wall','hole']
SUPPORT_STATES=['on_table','on_object','dropped','in_air','unknown']
def specs():
    marks={'type':'object','description':'Optional camera_name -> ONE [u,v] integer pixel pair (never a list of points).','additionalProperties':PIX}
    boxes = dict(type='object', minProperties=1, additionalProperties=BOX)
    base = schema(dict(ref=TEXT, label=TEXT, views=VIEWS, boxes=boxes, marks=marks,
                       mode=dict(enum=['auto','zoom_sam3','trace'])), ('ref','label'))
    base.update(anyOf=[dict(required=[key]) for key in ('views','boxes')],
                **{'if':dict(required=['mode'], properties=dict(mode=dict(const='trace'))),
                   'then':dict(required=['views'])})
    support_schema = schema(dict(
        ref=TEXT,
        support_z_m=NUM,
        support_state=dict(enum=SUPPORT_STATES),
        supported_by_uid=dict(type=['string','null']),
    ), ('ref',))
    support_schema['anyOf'] = [
        dict(required=['support_z_m']),
        dict(required=['support_state']),
        dict(required=['supported_by_uid']),
    ]
    def spec(name,description,props,required):
        return ToolSpec(name,description,schema(props,required))
    return [
        ToolSpec('inspect_zoom', 'Inspect a native xyxy box with optional [u,v] point and text fallback. Green is the box, cyan is SAM3.',
                 schema(dict(camera=TEXT, box=BOX, point=PIX, prompt=TEXT), ('camera','box')), readonly=True),
        spec('declare_objects','Declare changed or new visible material by ref. Map each camera to native boxes [u0,v0,u1,v1] or views polygons [[u,v],...], with optional marks [u,v]. Exclude robot parts and reserve [robot] for them. Send [] if unchanged.',
             {'objects':{'type':'array','items':base}},('objects',)),
        spec('mark_missing','Report a changed_instances UID visibly absent from its last location (lost) or hidden by the robot or another body (occluded). No declare_objects outline is needed for it.',
             {'uid':TEXT,'status':{'enum':['lost','occluded']},'reason':TEXT},('uid','status','reason')),
        spec('propose_identity','Associate a frame-local ref with a previous UID or declare a new identity using null.',
             {'ref':TEXT,'uid':{'type':['string','null']}},('ref','uid')),
        spec('set_shape_template','Set a dimensionless family and optional full extents in metres and yaw in degrees for this ref.',
             {'ref':TEXT,'family':{'enum':FAMILIES},'size_guess_m':SIZE,'yaw_deg':NUM},('ref','family')),
        ToolSpec('set_support',
                 'Declare a visible support state (on_table, on_object, dropped, in_air, unknown), optional bearer supported_by_uid, and/or support_z_m in slot-local world metres for this ref.',
                 support_schema),
        spec('mark_held','Propose a gripper binding for visible material between measured pads.',
             {'ref':TEXT,'held_by':{'enum':['left','right']}},('ref','held_by')),
        spec('mark_released','Report observed release of previously held material, optionally noting its visible support_state (on_table, on_object, dropped) and supported_by_uid.',
             {'ref':TEXT,'support_state':{'enum':SUPPORT_STATES},'supported_by_uid':{'type':['string','null']}},('ref',))]
class FrameFunctions:
    exchange_limit = 5
    def __init__(self):
        self.lock=threading.RLock()
        self.frame=None;self.calls=0;self.exchanges=0;self.errors=[]
        tools = specs()
        handlers = {s.name: self.handler(s.name) for s in tools}
        self.tools = {t.name: t for t in bind_tools(tools, provider_id='twin_writer', handlers=handlers)}
        objects = self.tools['declare_objects'].spec['input_schema']['properties']['objects']
        self.object_validator = Draft202012Validator(objects['items'])

    def _valid_missing_only(self):
        return (bool(self.missing)
                and not self.errors
                and self.entries.keys() <= self.declared
                and all(isinstance(v, dict) for v in self.missing.values()))

    @property
    def complete(self):
        with self.lock:
            missing_ready = self._valid_missing_only() and not self.counts.get('inspect_zoom')
            return (self.inventory or missing_ready) and not self.errors and self.entries.keys() <= self.declared

    def stop_review(self):
        """At a response boundary keep validated siblings and discard unbound peer edits."""
        with self.lock:
            if self.complete or not self.exchanges:
                return self.complete
            orphans = sorted(self.entries.keys() - self.declared)
            if orphans:
                self.errors.append(f'Undeclared refs {orphans} dropped. Resend their edits with the correct refs.')
                for ref in orphans:
                    del self.entries[ref]
            failure = sorted(self.errors)
            superseded = self.frame.get('superseded')
            repeated = failure and failure == self.last_failure
            self.partial = self.exchanges >= self.exchange_limit or bool(repeated or superseded and superseded())
            self.last_failure = failure
            return self.partial

    def begin(self,frame,previous):
        with self.lock:
            self.frame=frame;self.known={r['uid'] for r in previous}
            self.last_failure, self.partial, self.missing = [], False, {}
            self.counts={};self.entries={};self.declared=set();self.errors=[];self.calls=0;self.exchanges=0;self.inventory=False

    def _object_error(self, obj):
        # Bounds need the exposure as well as the schema, including for negative coordinates.
        error = next((e for e in self.object_validator.iter_errors(obj) if e.validator != 'minimum'), None)
        if error:
            return error.message
        if not obj['label'].strip() or not obj['ref'].strip():
            return 'Provide a nonempty label and frame-local ref.'
        cameras, marks = self.frame['public']['cameras'], obj.get('marks', {})
        views, boxes = obj.get('views', {}), obj.get('boxes', {})
        for name in sorted(views.keys() | boxes.keys() | marks.keys()):
            if name not in cameras:
                return f'Unknown camera {name}. Select from {list(cameras)}.'
            h, w = cameras[name]['image_size']
            points = views.get(name, []) + ([marks[name]] if name in marks else [])
            for u, v in points:
                if not (0 <= u < w and 0 <= v < h):
                    return f'camera={name} vertex={[u,v]} outside (width, height)=({w}, {h}). Use native pixels.'

            try:
                if name in boxes:
                    region(boxes[name], cameras[name])
                if name in views:
                    polygon_mask(views[name], cameras[name])
                if name in boxes and name in marks:
                    x, y, u, v = boxes[name]
                    a, b = marks[name]
                    if not (x <= a <= u and y <= b <= v):
                        return f'camera={name} choose a mark inside the box.'
            except ValueError as exc:
                return f'camera={name} {exc}'

    def inspect_zoom(self, camera, box, point=None, prompt=None):
        frame = self.frame
        if camera not in frame['rgb'] or self.partial or self.exchanges > self.exchange_limit:
            raise RequestRejected('Select a camera in the active review.')
        rgb, cam = frame['rgb'][camera], frame['public']['cameras'][camera]
        try:
            x, y, u, v = region(box, cam)
            pixel = point[::-1] if point else [(y+v)//2, (x+u)//2]
            zoom = zoom_segment(frame['sam'], rgb, cam, box=box, point=pixel, prompt=prompt)
        except ValueError as exc:
            raise RequestRejected(str(exc)) from exc
        image = zoom_overlay_png(rgb, zoom.crop_box_xyxy, agent_box=box, sam_mask=zoom.mask, point=pixel)
        area = int(zoom.mask.sum()) if zoom.mask is not None else 0
        return ToolOutput(images=[ImageAttachment(image, name='inspect_zoom_'+camera)], extra=dict(
            snapshot_id=frame['sid'], sam_status=zoom.status, score=zoom.score, mask_area_px=area,
            crop_box_xyxy=zoom.crop_box_xyxy, recommended_action='verify contour before zoom_sam3' if area else 'adjust mark or trace'))

    def _declare(self, objects):
        refs = [o.get('ref') for o in objects if isinstance(o, dict) and isinstance(o.get('ref'), str)]
        if len(set(refs)) != len(refs):
            raise RequestRejected('Use one unique ref per physical body, for example "a" and "b".')
        errors = []
        for i, obj in enumerate(objects):
            ref = obj.get('ref', i) if isinstance(obj, dict) else i
            if error := self._object_error(obj):
                errors.append(f'ref={ref}: {error}')
                continue
            self.declared.add(ref)
            entry = self.entries.setdefault(ref, {})
            for key in ('views','boxes','marks','mode'):
                entry.pop(key, None)
            entry.update(obj)
        self.inventory = self.inventory or not objects or bool(self.declared)
        if errors:
            raise RequestRejected(' '.join(errors) + ' Retry only rejected objects and their peer edits.')

    def handler(self,name):
        def apply(**args):
            with self.lock:
                if self.frame is None:raise RequestRejected('Start a current exposure before declaring objects.')
                if name == 'inspect_zoom':
                    self.calls += 1
                    return self.inspect_zoom(**args)
                if name=='declare_objects':
                    self._declare(args['objects'])
                elif name=='mark_missing':
                    uid=args['uid']
                    if uid not in self.known:raise RequestRejected('Use a UID from changed_instances.')
                    prev=self.missing.get(uid)
                    if prev=='conflict' or (isinstance(prev,dict) and prev['status']!=args['status']):
                        self.missing[uid]='conflict'
                        raise RequestRejected(f'Conflicting mark_missing status for {uid}.')
                    self.missing[uid]=args
                else:
                    ref=args.pop('ref')
                    if name=='propose_identity' and args['uid'] is not None and args['uid'] not in self.known:
                        raise RequestRejected('Use a UID from changed_instances or send {"ref":"a","uid":null}.')
                    if name=='propose_identity' and args['uid'] is not None and self.entries.get(ref, {}).get('supported_by_uid') == args['uid']:
                        raise RequestRejected('An object cannot support itself; choose a distinct supported_by_uid.')
                    if 'supported_by_uid' in args and args['supported_by_uid'] is not None:
                        bearer_uid = args['supported_by_uid']
                        if args.get('support_state') in ('on_table', 'dropped', 'in_air', 'unknown'):
                            raise RequestRejected('supported_by_uid can only be set with support_state="on_object".')
                        if bearer_uid not in self.known:
                            raise RequestRejected('Use a known bearer UID from changed_instances for supported_by_uid, or pass null.')
                        if self.entries.get(ref, {}).get('uid') == bearer_uid:
                            raise RequestRejected('An object cannot support itself; choose a distinct supported_by_uid.')
                        args.setdefault('support_state', 'on_object')
                    for k in ('yaw_deg','support_z_m'):
                        if k in args and not math.isfinite(args[k]):
                            raise RequestRejected(f'Use a finite {k}.')
                    if any(not math.isfinite(x) for x in args.get('size_guess_m',[])):
                        raise RequestRejected('Use three finite positive dimensions in metres, e.g. [0.04,0.03,0.02].')
                    if args.get('uid') and any(key!=ref and r.get('uid')==args['uid'] for key,r in self.entries.items()):
                        raise RequestRejected('Each UID names one physical body. Use null for a distinct new body.')
                    row=self.entries.setdefault(ref,{})
                    if 'support_state' in args:
                        args['support_state_explicit'] = True
                        if args['support_state'] in ('on_table', 'dropped', 'in_air', 'unknown'):
                            args['supported_by_uid'] = None
                            args['supported_by_explicit'] = True
                    if 'supported_by_uid' in args:
                        args['supported_by_explicit'] = True
                    if 'support_z_m' in args:
                        args['support_z_explicit'] = True
                    if name=='mark_released':
                        row.update(held_by=None,release_observed=True)
                        for k in ('support_state', 'supported_by_uid', 'support_state_explicit', 'supported_by_explicit'):
                            if k in args:
                                row[k] = args[k]
                    else:
                        row.update(args)
                self.calls+=1
                return ToolOutput(extra={'accepted':True,'function':name,'snapshot_id':self.frame['sid']})
        return apply
    def get_tool_schemas(self):return [t.spec for t in self.tools.values()]
    @property
    def tool_execution_seq(self):return self.calls
    def call(self,name,arguments):
        try:
            if name not in self.tools:raise RequestRejected('Choose a declared maintenance function.')
            # Validate array items separately so one malformed polygon cannot discard the batch.
            if name == 'declare_objects' and arguments.keys() == {'objects'} and isinstance(arguments['objects'], list):
                out = self.handler(name)(**arguments)
            else:
                out=self.tools[name].handler(**arguments)
        except RequestRejected as exc:out=ToolOutput(success=False,error=str(exc))
        with self.lock:
            if out.success:self.counts[name]=self.counts.get(name,0)+1
            if not out.success:self.errors.append(out.error)
        return ExecutionResult.completed(out)
    def finish(self):
        with self.lock:
            if self.exchanges < self.exchange_limit and not self.partial and not self.complete and not self._valid_missing_only():
                raise RequestRejected('Call declare_objects for each ref in the same parallel batch.')
            return [deepcopy(r) for k, r in self.entries.items() if k in self.declared]
