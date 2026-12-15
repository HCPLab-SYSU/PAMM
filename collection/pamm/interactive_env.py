"""Gymnasium environment for native actions and browser teleoperation."""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import time
from unittest.mock import patch
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .interactive_observer import PhysicalEvents, ObservedTravel, physical_states, finger_geometries
from .robots import profile as robot_profile
from .preference_labels import PREFERENCES, canonical_record, preference

SCHEMA = 'mm-interactive/1'
ROBOT_TIME_SCALE = 1.5                # step budget of a robot other than the Franka, x the Franka's


@dataclass(frozen=True)
class HistoryNode:
    previous: object
    transition: dict


@dataclass(frozen=True)
class ReplayModel:
    manifest: dict


def write_npz(stream, arrays, level=1):
    """Write arrays to an NPZ stream at the selected compression level."""
    import zipfile
    with zipfile.ZipFile(stream, mode='w', compression=zipfile.ZIP_DEFLATED, compresslevel=level,
                         allowZip64=True) as archive:
        for key, value in arrays.items():
            with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)


def dedupe_replay_steps(arrays):
    """Store pre-step replay values only where they differ from the step boundary."""
    states, controllers = arrays.get('replay_step_states'), arrays.get('replay_step_controller')
    if states is None or controllers is None or 'replay_states' not in arrays:
        return
    boundary_states, boundary_controllers = arrays['replay_states'][:-1], arrays['replay_controller'][:-1]
    if states.shape != boundary_states.shape:
        return
    differ = np.flatnonzero(np.any(states != boundary_states, axis=tuple(range(1, states.ndim)))
                            | (controllers != boundary_controllers))
    del arrays['replay_step_states'], arrays['replay_step_controller']
    arrays['replay_step_dedup'] = np.array('mm-replay-step-dedup/1')
    if len(differ):
        arrays['replay_step_states_rows'] = differ.astype(np.int64)
        arrays['replay_step_states_sparse'] = states[differ]
        arrays['replay_step_controller_rows'] = differ.astype(np.int64)
        arrays['replay_step_controller_sparse'] = controllers[differ]


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k,v in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _owned_fields(obj, exclude=()):
    from .sim_state import _plain
    # Copy controller fields together to preserve shared references.
    return deepcopy({k:v for k,v in vars(obj).items()
            if k not in exclude and (_plain(v) or isinstance(v,set))})


def _restore_fields(obj, values, exclude=()):
    current = _owned_fields(obj, exclude)
    for key in current.keys()-values.keys():
        delattr(obj,key)
    vars(obj).update(deepcopy(values))


class ContactMonitor:
    """Record contacts at each physics substep."""
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.frame = {}
        self.active = False
        self.names = [ctrl.env.sim.model.geom_id2name(i) or '' for i in range(ctrl.env.sim.model.ngeom)]
        self.robot_geoms = np.array([n.startswith(('robot0_', 'mobilebase0_', 'gripper0_')) for n in self.names])
        self.body_geoms = {}
        self.finger_ids=set(finger_geometries(ctrl.env))
        self.installed = []
        sim = ctrl.env.sim
        for method in ('step','step2'):
            original = getattr(sim,method)
            def observed(*args, _original=original, **kwargs):
                result = _original(*args,**kwargs)
                if self.active and not getattr(self.ctrl,'_guard_per_control_step',False):
                    self.observe()
                return result
            setattr(sim, method, observed)
            self.installed.append((method, original))

    def before(self):
        native = getattr(self.ctrl.env.sim.data, '_data', None)
        self._warnings_before = ([int(w.number) for w in native.warning] if native is not None else None)
        self.frame = dict(substeps=0, max_penetration_m=0., contacts={}, grasp_contacts={}, numerical_warnings=[])
        self.active = True

    def observe(self):
        self.frame['substeps'] += 1
        d = self.ctrl.env.sim.data
        held = getattr(self.ctrl,'_observed_held_body',None)
        moving = self.robot_geoms
        if held:
            if held not in self.body_geoms:
                self.body_geoms[held] = np.array([n.startswith(held.removesuffix('_main')+'_') for n in self.names])
            moving = moving | self.body_geoms[held]
        native = getattr(d, '_data', None)
        contacts = native.contact[:int(d.ncon)] if native is not None else d.contact
        candidates = (np.flatnonzero((contacts.dist < 0) & (moving[contacts.geom1] | moving[contacts.geom2]))
                      if native is not None else range(int(d.ncon)))
        for index in candidates:
            contact = contacts[int(index)]
            a,b = self.names[int(contact.geom1)], self.names[int(contact.geom2)]
            robot = lambda n:n.startswith(('robot0_','mobilebase0_','gripper0_'))
            body = lambda n: bool(held and n.startswith(held.removesuffix('_main')+'_'))
            tidy = lambda n:n.startswith(tuple(k+'_' for k in self.ctrl._semantic_specs))
            moving_a, moving_b = robot(a) or body(a), robot(b) or body(b)
            if a.startswith('gripper0_') and b.startswith('gripper0_'):
                continue
            intended = (int(contact.geom1) in self.finger_ids and tidy(b)) or (
                int(contact.geom2) in self.finger_ids and tidy(a))
            robot_object = (robot(a) and tidy(b)) or (robot(b) and tidy(a))
            if moving_a == moving_b:
                # Robot self collisions are still relevant, but its adjacent
                # links have native exclusions and are not reclassified here.
                if not ((robot(a) and robot(b)) or robot_object):
                    continue
            other = b if moving_a else a
            moving = a if moving_a else b
            if other.startswith(('floor','ground')) and moving.startswith('mobilebase0_'):
                continue
            depth = max(0., -float(contact.dist))
            if depth <= 0:
                continue
            key = '|'.join(sorted((a,b)))
            if intended:
                self.frame['grasp_contacts'][key]=max(depth,self.frame['grasp_contacts'].get(key,0.))
                if depth<=.005:
                    continue
            self.frame['contacts'][key] = max(depth,self.frame['contacts'].get(key,0.))
            self.frame['max_penetration_m'] = max(self.frame['max_penetration_m'],depth)

    def after(self):
        if self.active and getattr(self.ctrl,'_guard_per_control_step',False):
            self.observe()
        self.active = False
        native = getattr(self.ctrl.env.sim.data, '_data', None)
        if native is not None and self._warnings_before is not None:
            import mujoco
            for warning in ('mjWARN_BADQPOS','mjWARN_BADQVEL','mjWARN_BADQACC','mjWARN_BADCTRL'):
                index=int(getattr(mujoco.mjtWarning,warning))
                count=int(native.warning[index].number)-self._warnings_before[index]
                if count>0:
                    self.frame['numerical_warnings'].append(dict(kind=warning,count=count))
        return deepcopy(self.frame)


class PreferenceTidyEnv(gym.Env):
    metadata = {'render_modes':['rgb_array'], 'render_fps':20}

    def __init__(self, config=None, render_mode=None):
        if render_mode not in (None,'rgb_array'):
            raise ValueError('Only rgb_array rendering is supported')
        self.config = deepcopy(config or {})
        self.render_mode = render_mode
        self.ctx = None
        self._closed = True
        self._view = None
        self._history_head = None
        self.preference_scoring = 'online'
        self.observation_space = spaces.Dict(dict(
            image=spaces.Box(0,255,(224,224,3),np.uint8),
            wrist_image=spaces.Box(0,255,(224,224,3),np.uint8),
            state=spaces.Box(-np.inf,np.inf,(20,),np.float32),
            target=spaces.Box(0.,1.,(4,),np.float32)))
        self.action_space = spaces.Box(-1.,1.,(12,),np.float32)

    @contextmanager
    def _settings(self):
        settings = dict(PAMM_GRASP_ASSIST='0', PAMM_GRASP_ATTACHMENT='position',
            PAMM_COLLISION_NAV='1',
            PAMM_PASSIVE_SUPPORT_POLICY='bounded_support', PAMM_NAV_LINE_TRACKING='1')
        with patch.dict(os.environ,settings):
            yield

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.__dict__.pop("_minimap_bounds", None)
        self.__dict__.pop("_human_route_cache", None)
        cfg = canonical_record(dict(self.config, **deepcopy(options or {})))
        self.target = str(cfg.get('target',cfg.get('target_preference','G')))
        if self.target not in PREFERENCES or len(self.target)!=1:
            raise ValueError('target must be one of F,C,G,S')
        self.max_steps = int(cfg.get('max_steps',14000))
        self.guidance_enabled = bool(cfg.get('guidance',False))
        self.human_contact_response = cfg.get('human_contact_response', 'strict')
        if self.human_contact_response not in ('strict', 'annotate_v2'):
            raise ValueError('Unknown human contact response')
        self.preference_scoring = cfg.get('preference_scoring', 'online')
        if self.preference_scoring not in ('online', 'deferred'):
            raise ValueError('preference_scoring must be online or deferred')
        if self.max_steps<=0:
            raise ValueError('max_steps must be positive')
        from .collection_contract import SceneSeeds, object_seed_for
        from collection.scripts.make_v11_episode import episode
        from collection.scripts.collect_v11 import make_item
        from pamm.scene_setup import prepare_episode, _which_counter
        from .sim_evaluator import SimStateReader
        from .live_planner import InteractivePlanner
        n = int(cfg.get('n_tidy',4))
        default_seed = int(seed if seed is not None else cfg.get('seed',0))
        raw_seeds = dict(cfg.get('seeds',{}))
        raw_seeds.setdefault('env_seed',default_seed)
        raw_seeds.setdefault('object_seed',object_seed_for(n,default_seed % 100000000))
        seeds = SceneSeeds(**raw_seeds)
        ep = deepcopy(cfg.get('episode')) or episode(n,seeds.object_seed,cfg.get('conflict','FxC'))
        item = make_item(ep,n,seeds,self.target)
        if cfg.get('augmentation_magnitude'):
            item['augmentation_magnitude'] = dict(cfg['augmentation_magnitude'])
        with self._settings():
            ctx,error = prepare_episode(ep,item,n,admission_profile='interactive')
        if ctx is None:
            raise RuntimeError('Interactive scene preparation rejected: '+json.dumps(jsonable(error)))
        # Robot (pamm/robots/profile.py): PAMM_ROBOT=G1DDex1 moves the prepared (PandaOmron-admitted) scene
        # onto the G1-D.
        self.robot = os.environ.get('PAMM_ROBOT', 'PandaOmron')
        self.source_identity = None
        profile = robot_profile.get(self.robot)
        ctx,self.source_identity = profile.adopt_scene(self,ctx)
        self.ctx,self.env,self.ctrl = ctx,ctx['env'],ctx['ctrl']
        self._closed = False
        # max_steps is a time budget written for the catalog's 20 Hz robot; a robot stepping faster (G1-D, 30 Hz)
        # gets the same simulated time, not two thirds of it.
        self.max_steps = int(round(self.max_steps * float(getattr(self.env, "control_freq", 20)) / float(cfg.get('max_steps_hz', 20))))
        if profile.scales_time_budget:
            self.max_steps = int(round(self.max_steps * float(cfg.get('robot_time_scale', ROBOT_TIME_SCALE))))
        self.cfg,self.episode,self.item,self.seeds = cfg,ep,item,seeds
        self.fixtures,self.specs = ctx['fixtures'],self.ctrl._semantic_specs
        for name, spec in self.specs.items():
            spec.setdefault('asset_variant', ctx.get('assets_used', {}).get('variants', {}).get(name))
        expected_dim = profile.action_dim
        if self.env.action_dim!=expected_dim:
            self.close()
            raise ValueError('Native action dimension changed; expected %d' % expected_dim)
        self.ctrl.grasp_assist = False
        self.ctrl._sticky_body = self.ctrl._sticky_grasp = None
        from .interactive_fastpath import install as install_fastpath
        self.fastpath = install_fastpath(self.env, self.ctrl) if cfg.get('fastpath', True) else None
        self.ctrl._observed_held_body = None
        self.ctrl._staged_objects = set()
        self.ctrl._n_successful_takes = 0
        self.ctrl._motion_stack = ['interactive']
        low,high = self.env.action_spec
        self.action_space = spaces.Box(np.asarray(low,np.float32),np.asarray(high,np.float32),dtype=np.float32)
        self.action_space.seed(seed)
        self.reader = SimStateReader(self.env,ctx['specs'],self.fixtures)
        self.planner = InteractivePlanner(self.ctrl,self.specs,self.fixtures,self.target,
            self.reader.component_history,surface_at=lambda xy:_which_counter(self.env,xy))
        self.ctrl._live_planner = self.planner
        self.planner.route = self._guidance_route
        with self._settings():
            self.rec = self._recorder_class()(self.env,self.reader,self.ctrl,fixtures=self.fixtures)
        self.defer_images = bool(cfg.get('defer_images', False))
        self.rec.render_images = not self.defer_images
        self._model_ref = ReplayModel(self.rec.replay_model)
        self.rec.terminal_bonus = 10.
        self.states = physical_states(self.ctrl,self.specs,self.fixtures)
        # Highest surface the objects start on (counters / island): the carry
        # height reference that does not drop as objects go into drawers.
        start = [s['support_z'] for s in self.states.values() if s.get('support_z') is not None]
        self.work_surface_z = max(start) if start else None
        self.observer = PhysicalEvents(self.states)
        self._initial_component_states = deepcopy(self.reader.last_component_states)
        self.rec.component_provider = self._record_components
        self.rec.object_travel = ObservedTravel(self.ctrl,self.specs,self.observer)
        self.contact_monitor = ContactMonitor(self.ctrl)
        # Hand position of the reset (tucked) arm in the arm frame: the travel
        # pose assisted navigation retracts to before the base moves.
        self.rest_hand = self._robot().rest_hand(self)
        self.steps = 0
        self._terminated = self._truncated = self._awarded = False
        self.end_reason = None
        self._history_head = None
        self._request = None
        self._request_start = 0
        self._request_origin = None
        self._guidance_error = None
        self.segments = []
        self._decision_head = None
        self.scores = deepcopy(self.rec.initial_components)
        if self.preference_scoring == 'deferred':
            from .preference_components import pending_components
            self.scores = pending_components(self.states)
        self.quality_events = []
        self._quality_memory = {}
        self.control_source = 'human'
        self.boundary_events = []
        self.quality = dict(normal_behavior=None, automatic_pass=False,
            collision_depth_m=0.,drops=0,joint_limit_margin=None,jitter=0.,events=[])
        self.path = [self.ctrl.obj_pos('mobilebase0_base')[:2].tolist()]
        self._previous_arm_delta = None
        self._previous_arm = self.rec._pending_obs['state'][:7].copy()
        self.initial_components = deepcopy(self.scores)
        from .initial_state import identity
        from collection.scripts.verify_scene_seed_contract import fixture_manifest
        from .collection_contract import manifest_digest
        self.room_identity = manifest_digest({name:{k:v for k,v in fixture.items() if k in ('type','pos','size')}
            for name,fixture in fixture_manifest(self.env).items()})
        self.initial_state_id,self.initial_snapshot = identity(ctx,self.room_identity)
        self.request = dict(episode=ep,n_tidy=n,seeds=asdict(seeds),target=self.target,
                            max_steps=self.max_steps,admission_profile='interactive',grasp_assist=False,
                            preference_scoring=self.preference_scoring)
        # Scene generation is finished: the planner may now reuse stand searches and nav grids.
        self.ctrl._planning_memo = True
        if self.guidance_enabled:
            self._advance_guidance()
        return self._observation(),self._info()

    def _robot(self):
        return robot_profile.of(self)

    def _recorder_class(self):
        return self._robot().recorder_class()

    def _grip_site(self):
        side = getattr(getattr(self.env, '_active_arm', None), 'side', 'right')
        return 'gripper0_%s_grip_site' % side

    def _assert_open(self):
        if self._closed or self.ctx is None:
            raise RuntimeError('Call reset() before using the environment')

    def _no_assist(self):
        from .grasp_constraint import slots
        if self.ctrl.grasp_assist or self.ctrl._sticky_body is not None or self.ctrl._sticky_grasp is not None:
            raise RuntimeError('Interactive environment forbids grasp assistance')
        if slots(self.env.sim):
            raise RuntimeError('Interactive model contains grasp assistance welds')

    def _guidance_route(self, name):
        """Estimate a route for operator guidance."""
        from .scene_placement import LayoutSampler
        from .motion_primitives import container_place_target
        from .navigation_cost import destination_stands, path_length
        from .pick_approach import geometric_grasp_stands
        from .assist import plan_path
        ctrl=self.ctrl
        point=ctrl.obj_pos(name+'_main')
        sampler=LayoutSampler(self.env,ctrl,list(self.specs.values()))
        spec=self.specs[name]
        destination=(ctrl.obj_pos('c_tray_main') if spec['home']=='tray' else
                     container_place_target(self.env,self.fixtures[spec['home']]))
        starts=geometric_grasp_stands(sampler,point)[:3]
        goals=destination_stands(ctrl,destination,self.fixtures[spec['home']])[:2]
        origin=ctrl.obj_pos('mobilebase0_base')[:2]
        best=None
        for start in starts:
            approach=plan_path(ctrl,origin,np.asarray(start))
            if approach is None:
                continue
            for goal in goals:
                carry=ctrl._plan_path_astar(np.asarray(start),np.asarray(goal))
                if carry is None:
                    continue
                cost=path_length(origin,approach)+path_length(start,carry)
                candidate=dict(cost=cost,grasp_stand=np.asarray(start).tolist(),home_stand=np.asarray(goal).tolist(),
                    approach_path=jsonable(approach),carry_path=jsonable(carry),
                    estimate='guidance_geometry_only',physical_execution_feasibility='unknown',
                    usable_as_greedy_numerator=False)
                if best is None or cost<best['cost']:
                    best=candidate
        if self._robot().straight_line_guidance:
            legs=float(np.linalg.norm(np.asarray(point)[:2]-np.asarray(origin)))+float(
                np.linalg.norm(np.asarray(destination)[:2]-np.asarray(point)[:2]))
            return dict(cost=1.3*legs,grasp_stand=(best or {}).get('grasp_stand'),home_stand=(best or {}).get('home_stand'),
                estimate='g1d_straight_line_x1.3',physical_execution_feasibility='unknown',usable_as_greedy_numerator=False)
        return best or dict(cost=None,reason=['guidance_geometry_path_unavailable'],
            physical_execution_feasibility='unknown',usable_as_greedy_numerator=False)

    def _advance_guidance(self):
        if not self.guidance_enabled:
            return
        from .sim_state import preview_motion
        try:
            with self._settings(), preview_motion(self.ctrl):
                if self.planner.decisions:
                    self._decision_head = HistoryNode(self._decision_head, deepcopy(self.planner.decisions[-1]))
                action = self.planner.next_action()
            self._request = action
            self._request_start = self.steps
            self._request_origin = deepcopy(self.states)
            self._guidance_error = None
        except Exception as exc:
            self._request = None
            self._guidance_error = repr(exc)

    def replan(self):
        self._assert_open()
        if not self.guidance_enabled:
            return dict(enabled=False)
        if self._request is not None and self.planner.decisions:
            self.planner.decisions[-1].update(guidance_abandoned=True,executed_steps=self.steps-self._request_start)
            kind,name = self._request
            if kind!='stage':
                self.planner.placed_attempts.discard(name)
            else:
                self.planner.stage_deferred[name] = self.planner.progress_epoch-1
        self._advance_guidance()
        return self.guidance()


    def set_contact_response(self, policy):
        if policy not in ('strict', 'annotate_v2'):
            raise ValueError('Unknown contact response')
        self.ctrl._human_contact_response = policy

    def operator_feedback(self):
        from .interactive_feedback import feedback
        return feedback(self)

    def step(self, action):
        self._assert_open()
        if self._terminated or self._truncated:
            raise RuntimeError('Episode ended; reset or restore an earlier checkpoint')
        action = np.asarray(action,np.float32)
        if action.shape!=self.action_space.shape or not np.isfinite(action).all() or not self.action_space.contains(action):
            raise ValueError('Action must be finite, of the native dimension and within action_spec')
        self._no_assist()
        self.ctrl._observed_held_body = self.observer.held+'_main' if self.observer.held else None
        self.ctrl._motion_stack = ['interactive']
        recent = self.observer.held or self.observer.last_held
        fixture = self.fixtures.get(self.specs[recent]['home']) if recent else None
        self.ctrl._placement_context = (dict(body=recent+'_main', fixture=fixture.name)
            if recent and fixture is not None else None)
        self.contact_monitor.before()
        before_time=float(self.env.sim.data.time) if hasattr(self.env.sim.data,'time') else None
        pending={k:getattr(self.rec,k) for k in ('_step_replay','_step_obs')}
        travel_pending=self.rec.object_travel.pending
        from .furniture_guard import FurnitureDisturbance
        try:
            with self._settings():
                self.env.step(action)
        except FurnitureDisturbance as exc:
            self.contact_monitor.active=False
            if before_time is not None and float(self.env.sim.data.time)!=before_time:
                raise RuntimeError('Furniture guard interrupted a partial physical action') from exc
            vars(self.rec).update(pending)
            self.rec.object_travel.pending=travel_pending
            event=dict(kind='furniture_guard_before_action',step=self.steps,severe=True,
                executed=False,attempted_action=action.tolist(),reason=str(exc))
            self.quality_events.append(event)
            self.boundary_events.append(event)
            self.quality.update(normal_behavior=False,automatic_pass=False,review_required=True,
                events=deepcopy(self.quality_events[-20:]))
            self._truncated=True
            self.end_reason='furniture_guard_before_action'
            return self._observation(),0.,False,True,self._info()
        contacts = self.contact_monitor.after()
        from .geometry_query import geometry_queries
        with geometry_queries(self.env):
            return self._record_physical_step(action, contacts)

    def _record_components(self):
        from .preference_components import pending_components
        states = self.reader.component_states(self.states)
        self.reader.component_history.n_take = self.observer.takes
        if self.preference_scoring == 'deferred':
            self.reader.component_history.observe(states, history_only=True)
            return pending_components(states)
        result = self.reader.component_history.observe(states)
        result['subcomponents'].update(pending_components(states)['subcomponents'])
        return result

    def _record_physical_step(self, action, contacts):
        self.states = physical_states(self.ctrl,self.specs,self.fixtures)
        emitted = self.observer.observe(self.states,bool(action[self.ctrl.g0]>=0.))
        self.ctrl._n_successful_takes = self.observer.takes
        self.ctrl._staged_objects = set(self.observer.staged)
        self.ctrl._observed_held_body = self.observer.held+'_main' if self.observer.held else None
        with self._settings():
            self.rec._on_step(action)
        self.steps += 1
        last = self.rec.transitions[-1]
        last.pop('replay_model',None)
        self.scores = deepcopy(last['reward_components'])
        self._terminated = bool(self.states) and all(s['home'] is True and s['stable'] and s['released'] for s in self.states.values())
        reward = 10. if self._terminated and not self._awarded else 0.
        self._awarded |= self._terminated
        previous_quality_count=len(self.quality_events)
        self._update_quality(contacts,emitted)
        from .interactive_quality import RESPONSE
        advisory = getattr(self.ctrl, '_human_contact_response', 'strict') == RESPONSE
        severe = next((e for e in self.quality_events if e.get('severe') and
            (not advisory or e['kind'] == 'invalid_physics')), None)
        if severe:
            self._truncated = True
            self._terminated = False
            reward = 0.
            self.end_reason = severe['kind']
        elif self._terminated:
            self.end_reason = 'success'
        elif self.steps>=self.max_steps:
            self._truncated = True
            self.end_reason = 'step_limit'
        last.update(control_source=getattr(self,'control_source','human'),contact_response=getattr(self.ctrl, '_human_contact_response', 'strict'),reward=float(reward),reward_components=deepcopy(self.scores),done=self._terminated,
            terminal_event=float(reward),terminated=self._terminated,truncated=self._truncated,
            physical_events=deepcopy(emitted),quality=deepcopy(self.quality),
            evaluation_contacts=deepcopy(contacts),
            quality_events_added=deepcopy(self.quality_events[previous_quality_count:]))
        if hasattr(self.reader, 'last_component_states'):
            last['preference_evidence'] = dict(schema='mm-human-preference-evidence/1',
                step=self.steps, states=deepcopy(self.reader.last_component_states), n_take=self.observer.takes)
        self._history_head = HistoryNode(self._history_head,last)
        self.path.append(self.ctrl.obj_pos('mobilebase0_base')[:2].tolist())
        self._close_observed_requests(emitted)
        last['physical_events'] = deepcopy(emitted)
        last['segments_added'] = [deepcopy(s) for s in self.segments if s['t1']==self.steps]
        return self._observation(),float(reward),self._terminated,self._truncated,self._info()

    def _close_observed_requests(self,emitted):
        for event in emitted:
            if event['kind'] not in ('home','stage','putdown'):
                continue
            if event.get('late_settle'):
                # Same physical segment, re-judged after settling.
                for segment in reversed(self.segments):
                    if segment['obj']==event['obj']:
                        segment.update(kind='home',late_settle_step=self.steps,operation_outcome='success')
                        break
            else:
              self.segments.append(dict(i=len(self.segments),obj=event['obj'],kind=event['kind'],
                t0=next((e['step']-1 for e in reversed(self.observer.events) if e['obj']==event['obj'] and e['kind']=='take'),self.steps-1),
                t1=self.steps,operation_outcome='success' if event['kind']!='putdown' else 'uncertain',evidence=deepcopy(event)))
            if self._request is None:
                continue
            kind,name = self._request
            # A still-open stage request may span retries. Judge its actual
            # movement from the request origin, not just the last regrasp.
            completed_retry = False
            if event['obj'] == name and kind == 'stage' and event['kind'] == 'putdown':
                origin = (self._request_origin or {}).get(name, {}).get('pos')
                state = self.states[name]
                completed_retry = bool(origin is not None and state.get('released') and
                    state.get('stable') and state.get('support') and not state.get('home') and
                    np.linalg.norm(np.asarray(state['pos'])-np.asarray(origin)) > .02)
                if completed_retry:
                    self.observer.staged.add(name)
                    self.ctrl._staged_objects = set(self.observer.staged)
                    event['stage_request_completed'] = dict(
                        origin=list(origin), actual_position=list(state['pos']),
                        reason='stable_supported_displacement_since_request')
            if event['obj']==name and ((kind=='stage' and (event['kind']=='stage' or completed_retry)) or
                    (kind!='stage' and event['kind']=='home')):
                if self.planner.decisions and self.planner.decisions[-1].get('selected')==name:
                    self.planner.report_execution(dict(kind=kind,obj=name,inside=event['home'],
                        placement_evidence=event),self.steps-self._request_start)
                self._advance_guidance()

    def _update_quality(self,contacts,emitted):
        if getattr(self.ctrl, '_human_contact_response', 'strict') == 'annotate_v2':
            return self._annotate_quality(contacts,emitted)
        depth = float(contacts['max_penetration_m'])
        if depth>.005:
            self.quality_events.append(dict(kind='severe_penetration',step=self.steps,severe=True,evidence=contacts))
        for event in emitted:
            if event['kind']=='drop':
                self.quality_events.append(dict(kind='drop',step=self.steps,obj=event['obj'],severe=False))
        latch = getattr(self.ctrl,'_furniture_watch',{}).get('latch')
        if latch:
            self.quality_events.append(dict(kind='furniture_disturbance',step=self.steps,severe=True,evidence=deepcopy(latch)))
        d,m = self.env.sim.data,self.env.sim.model
        if contacts.get('numerical_warnings') or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            self.quality_events.append(dict(kind='invalid_physics',step=self.steps,severe=True))
        margins = []
        for j in range(m.njnt):
            if m.jnt_limited[j] and (m.joint_id2name(j) or '').startswith('robot0_'):
                q = float(d.qpos[int(m.jnt_qposadr[j])])
                margins.append(min(q-float(m.jnt_range[j,0]),float(m.jnt_range[j,1])-q))
        arm = self.rec.final_obs['state'][:7]
        delta = arm-self._previous_arm
        jitter = float(np.linalg.norm(delta-self._previous_arm_delta)/.05**2) if self._previous_arm_delta is not None else 0.
        self._previous_arm,self._previous_arm_delta = arm.copy(),delta.copy()
        singularity = None
        if hasattr(m,'_model'):
            import mujoco
            jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
            mujoco.mj_jacSite(m._model,d._data,jp,jr,m.site_name2id('gripper0_right_grip_site'))
            dofs=[int(m.jnt_dofadr[j]) for j in range(m.njnt)
                  if int(m.jnt_qposadr[j]) in self.ctrl.arm_adr]
            singularity=float(np.linalg.svd(np.vstack((jp[:,dofs],jr[:,dofs])),compute_uv=False)[-1]) if dofs else None
        self.quality = dict(normal_behavior=False if self.quality_events else None,
            automatic_pass=False,collision_depth_m=depth,contacts=contacts,
            drops=sum(e['kind']=='drop' for e in self.quality_events),
            joint_limit_margin=min(margins) if margins else None,jitter=jitter,singularity_min_sv=singularity,
            events=deepcopy(self.quality_events[-20:]),review_required=True)

    def _annotate_quality(self,contacts,emitted):
        """Annotate-only policy: flags per frame, a short event log, no rejection."""
        from .interactive_quality import frame
        if not hasattr(self,'_quality_memory'):
            self._quality_memory = {}
        flags,events = frame(self,contacts,emitted)
        self.quality_events.extend(events)
        invalid = any(e['kind']=='invalid_physics' for e in self.quality_events)
        arm = self.rec.final_obs['state'][:7]
        self._previous_arm,self._previous_arm_delta = arm.copy(),arm-self._previous_arm
        self.quality = dict(policy='annotate_v2',normal_behavior=not invalid,automatic_pass=not invalid,
            flags=flags,collision_depth_m=float(contacts['max_penetration_m']),
            contacts=dict(max_penetration_m=float(contacts['max_penetration_m']),
                contacts=dict(sorted(contacts.get('contacts',{}).items(),key=lambda i:-i[1])[:6])),
            drops=sum(e['kind']=='drop' for e in self.quality_events),
            events=deepcopy(self.quality_events[-12:]),review_required=False)

    def _observation(self):
        raw = self.rec.final_obs or self.rec._pending_obs
        target = np.zeros(4,np.float32)
        target[PREFERENCES.index(preference(self.target))] = 1.
        return {**{k:np.array(raw[k],copy=True) for k in ('image','wrist_image','state')},'target':target}

    def _info(self):
        raw = self.rec.final_obs or self.rec._pending_obs
        return dict(schema=SCHEMA,target_preference=self.target,step=self.steps,control_hz=int(round(getattr(self.env, "control_freq", 20))),
            success=self._terminated,terminated=self._terminated,truncated=self._truncated,end_reason=self.end_reason,
            preference_components=deepcopy(self.scores),scores=deepcopy(self.scores),quality=deepcopy(self.quality),
            physical_events=deepcopy(self.observer.events[-20:]),objects=deepcopy(self.states),
            privileged=np.array(raw['priv'],copy=True),grasp_assist=False,
            room_identity=self.room_identity,initial_state_id=self.initial_state_id,
            object_travel=self.rec.object_travel.summary({n:s['home'] for n,s in self.states.items()}))

    def action_metadata(self):
        self._assert_open()
        neutral = np.zeros(self.env.action_dim,np.float32)
        neutral[self.ctrl.g0:self.ctrl.g1] = -1.
        splits = {k:list(v) for k,v in self.env.robots[0]._action_split_indexes.items()}
        splits = self._robot().action_layout(self, splits, neutral)
        return dict(dimension=int(self.env.action_dim),mode_index=11,frequency_hz=int(round(getattr(self.env, "control_freq", 20))),keyboard_control_profile='keyboard_hold_v1',
            robot=getattr(self,'robot','PandaOmron'),active_arm=getattr(getattr(self.env,'_active_arm',None),'side',None),
            low=self.action_space.low.tolist(),
            high=self.action_space.high.tolist(),neutral=neutral.tolist(),
            splits=splits,
            mode_description='Native last dimension: >0 desired-goal/base hold; <=0 achieved-goal incremental')

    def keyboard_action(self, requested):
        return self._robot().keyboard_action(self, requested)

    def interaction_context(self):
        """Return the current interaction target."""
        name = self.observer.held or (self._request[1] if self._request else None)
        phase = 'navigate'
        stand, stage, route = None, {}, {}
        if self._request is not None:
            kind, requested = self._request
            decision = self.planner.decisions[-1] if self.planner.decisions else {}
            route = decision.get('routes', {}).get(requested, {})
            options = decision.get('stage_candidate_evidence', {}).get(requested, {}).get('targets', [])
            stage = options[0] if kind == 'stage' and options else {}
            held = self.observer.held == requested
            stand = stage.get('stand') if held and kind == 'stage' else route.get('home_stand' if held else 'grasp_stand')
            base_xy = self.ctrl.obj_pos('mobilebase0_base')[:2]
            target_xy = self.states[requested]['pos'][:2]
            near = (np.linalg.norm(base_xy-np.asarray(stand)[:2]) < .3 if stand is not None
                    else np.linalg.norm(base_xy-np.asarray(target_xy)) < .8)
            phase = ('place' if near else 'carry') if held else ('grasp' if near else 'navigate')
        if self.observer.held and (self._request is None or self.observer.held != self._request[1]):
            phase = 'carry'
        data = self.env.sim.data
        rotation = np.asarray(data.get_body_xmat('mobilebase0_base')).reshape(3, 3)
        return dict(target=name, phase=phase, stand=stand, stage=stage, route=route,
            gripper=np.array(data.get_site_xpos(self._grip_site()), copy=True).tolist(),
            yaw=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
            objects={n: {k:deepcopy(s.get(k)) for k in ('pos','support_z')} for n,s in self.states.items()})

    def guidance(self):
        """Return planner suggestions for the current state."""
        self._assert_open()
        request = None
        planned = []
        if self._request is not None:
            kind,name = self._request
            held = self.observer.held==name
            context = self.interaction_context()
            stage, stand = context['stage'], context['stand']
            base_xy = self.ctrl.obj_pos('mobilebase0_base')[:2]
            phase = context['phase']
            from .asset_semantics import display_name
            request = dict(kind=kind,obj=name,home=self.specs[name]['home'],phase=phase,carrying=held,
                display_name=display_name(self.specs[name].get('asset_variant'),self.specs[name].get('asset')),
                destination=('暂存台面' if kind=='stage' else dict(drawer='抽屉',tray='托盘',sink='水槽').get(self.specs[name]['home'],self.specs[name]['home'])) if held else '物品抓取站位',
                navigation_target=stand, route_status='unavailable', route_safety='geometry_advice_only')
            if stage:
                request['stage_target'] = stage.get('target')
                request['stage_surface'] = stage.get('source_surface')
                target = stage.get('target')
                mates = [peer for peer in self.specs if peer != name and
                    self.planner._related(name, peer) and not self.states[peer].get('home')]
                if target is not None and mates:
                    peer = min(mates, key=lambda n: float(np.linalg.norm(
                        np.asarray(self.states[n]['pos'])[:2]-np.asarray(target)[:2])))
                    request['stage_neighbor'] = peer
                    request['stage_neighbor_name'] = display_name(
                        self.specs[peer].get('asset_variant'), self.specs[peer].get('asset'))
                    request['stage_instruction'] = '暂存到' + request['stage_neighbor_name'] + '旁边的标记落点'
                    request['destination'] = request['stage_instruction'] if held else '先抓取，再' + request['stage_instruction']
                else:
                    request['stage_instruction'] = '暂存到地图标记落点'
            request['task_label'] = ('暂存聚拢' if kind == 'stage' else
                '从暂存处取回并归位' if kind == 'place_from_stage' else '归位')
            state = self.states[name]
            request['release_pending'] = bool(held and state.get('supported'))
            request['physical_instruction'] = ('已接触支撑面；停止下压，张爪并撤离，等待确认脱手。'
                if request['release_pending'] else '')
            if stand is not None:
                goal_key = (kind,name,held,tuple(np.asarray(stand)[:2]))
                key = (*goal_key,tuple(np.round(base_xy,1)))
                cached = getattr(self,'_human_route_cache',None)
                now = time.monotonic()
                if (cached is None or cached[0][:4]!=goal_key or
                        (cached[0]!=key and now-cached[2]>=1.5)):
                    path = self.ctrl._plan_path_astar(base_xy,np.asarray(stand)[:2])
                    self._human_route_cache = (key,jsonable(path) if path is not None else [],now)
                planned = self._human_route_cache[1]
                request['route_status'] = 'available' if planned else 'unavailable'
        base = self.ctrl.obj_pos('mobilebase0_base')
        rotation = np.asarray(self.env.sim.data.get_body_xmat('mobilebase0_base')).reshape(3,3)
        from .asset_semantics import display_name
        objects = [dict(self.specs[n],position=s['pos'],held=self.observer.held==n,
            stable=s['stable'],released=s['released'],is_home=s['home'],
            display_name=display_name(self.specs[n].get('asset_variant'),self.specs[n].get('asset')))
            for n,s in self.states.items()]
        fixtures = []
        for name,fx in self.env.fixtures.items():
            pos = np.asarray(getattr(fx,'pos',[0,0,0])).tolist()
            size = np.asarray(getattr(fx,'size',[.1,.1,.1])).tolist()
            fixtures.append(dict(name=name,xy=pos[:2],size=size[:2]))
        return jsonable(dict(enabled=self.guidance_enabled,target_preference=self.target,step=self.steps,
            requested_action=request,instruction=self.env.get_ep_meta().get('lang','Tidy the kitchen'),
            objects=objects,scores=self.scores,quality=self.quality,planner_error=self._guidance_error,
            map=dict(robot=dict(xy=base[:2].tolist(),yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))),
                     objects=objects,fixtures=fixtures,planned_path=planned,actual_path=self._sparse_path(),
                     bounds=self._top_bounds(), projection="orthographic_xy_north_up",
                     target=(request or {}).get("navigation_target"),
                     stage_target=(request or {}).get("stage_target"))))

    def minimap_live(self):
        """Robot pose and object positions at this instant, sent with each
        rendered frame: the map in the status can be up to 0.5 s older than
        the top image it is drawn over."""
        base = self.ctrl.obj_pos('mobilebase0_base')
        rotation = np.asarray(self.env.sim.data.get_body_xmat('mobilebase0_base')).reshape(3,3)
        return dict(robot=dict(xy=base[:2].tolist(),yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))),
                    objects={n:self.ctrl.obj_pos(n+'_main')[:2].tolist() for n in self.specs})

    def _sparse_path(self, spacing=.05):
        """Sample the base path for the map at the requested spacing."""
        path = self.path
        cache = getattr(self, '_sparse_path_cache', None)
        if cache is None or cache[2] is not path or cache[0] > len(path):
            cache = [0, [], path]
        sparse = cache[1]
        for point in path[cache[0]:]:
            if not sparse or (point[0]-sparse[-1][0])**2 + (point[1]-sparse[-1][1])**2 >= spacing**2:
                sparse.append(point)
        cache[0] = len(path)
        self._sparse_path_cache = cache
        return sparse + path[-1:] if path and sparse[-1] is not path[-1] else list(sparse)

    def render_views(self,size=448):
        self._assert_open()
        if type(size) is not int or size<64 or size>2048:
            raise ValueError('Render size must be an integer between 64 and 2048')
        from .observation_view import ObservationView
        if self._view is None or self._view_size!=size:
            if self._view is not None:
                self._view.close()
            self._view,self._view_size = ObservationView(self.env.sim),size
        self._view.refresh(self.env.sim)
        cameras = self._robot().cameras(self)
        views = {key:self._view.render(size,size,camera) for key,camera in cameras}
        views['top'] = self._render_top_down(size)
        from .interactive_camera import SideCamera
        pose = SideCamera().resolve(self.interaction_context(), {})
        views['side'] = self._view.render_side(size, pose)
        return views

    def _top_bounds(self):
        if not hasattr(self, '_minimap_bounds'):
            points = [self.ctrl.obj_pos('mobilebase0_base')[:2]]
            for fx in self.env.fixtures.values():
                pos = np.asarray(getattr(fx, 'pos', [0., 0., 0.]))[:2]
                size = np.asarray(getattr(fx, 'size', [.1, .1, .1]))[:2]
                points.extend([pos-size/2, pos+size/2])
            points = np.asarray(points)
            lo, hi = points.min(axis=0)-.4, points.max(axis=0)+.4
            center, span = (lo+hi)/2, max(float(np.max(hi-lo)), 2.)
            self._minimap_bounds = [*(center-span/2), *(center+span/2)]
        return list(self._minimap_bounds)

    def _render_top_down(self, size):
        return self._view.render_top(size, self._top_bounds())

    def render(self):
        return self.render_views(448)['base']

    def checkpoint(self):
        self._assert_open()
        from .replay_state import snapshot
        components = {}
        for i,robot in enumerate(self.env.robots):
            components[str(i)] = dict(parts={n:_owned_fields(c) for n,c in robot.part_controllers.items()},
                recent={k:deepcopy(v) for k,v in vars(robot).items() if k.startswith('recent_')},
                composite=_owned_fields(robot.composite_controller) if hasattr(robot,'composite_controller') else None)
        return dict(schema=SCHEMA,initial_state_id=self.initial_state_id,physics=snapshot(self.ctrl),
            model_ref=getattr(self,'_model_ref',None),
            ctrl=_owned_fields(self.ctrl,('env','on_step','_live_planner')),
            planner=_owned_fields(self.planner,('ctrl','specs','fixtures','history','surface_at','decisions')),
            decision_head=self._decision_head,
            active_decision=deepcopy(self.planner.decisions[-1]) if self.planner.decisions else None,
            reader=_owned_fields(self.reader,('env','fixtures','component_history')),
            component_history=_owned_fields(self.reader.component_history),
            observer=_owned_fields(self.observer,('events',)),travel=_owned_fields(self.rec.object_travel,('ctrl','observer','position')),
            env={k:deepcopy(getattr(self.env,k)) for k in ('timestep','cur_time','done','_obs_cache') if hasattr(self.env,k)},
            observables={n:_owned_fields(o) for n,o in getattr(self.env,'_observables',{}).items()},
            robot_components=components,np_random=np.random.get_state(),python_random=random.getstate(),
            env_rng=deepcopy(self.env.rng.bit_generator.state) if hasattr(getattr(self.env,'rng',None),'bit_generator') else None,
            gym_rng=deepcopy(self.np_random.bit_generator.state),action_rng=deepcopy(self.action_space.np_random.bit_generator.state),
            local={k:deepcopy(getattr(self,k,{} if k=='_quality_memory' else None)) for k in ('steps','_terminated','_truncated','_awarded','end_reason',
                '_request','_request_start','_request_origin','_guidance_error','scores','quality','boundary_events',
                'states','_previous_arm','_previous_arm_delta','_quality_memory')},
            recorder={k:getattr(self.rec,k) for k in ('_pending_obs','final_obs','_pending_replay','_step_replay','_step_obs','_terminal_awarded')},
            history_head=self._history_head,
            g1d_command=self._robot().command_snapshot(self))     # key kept: saved checkpoints use it

    def _replace_native_model(self, manifest):
        """Rebind all model-owning adapters on crash recovery, before state restore."""
        from .replay_state import restore_model
        from .motion_primitives import ArmController
        if self._view is not None:
            self._view.close()
            self._view=None
        self.rec.close()
        original=self.env.step
        while True:
            unwrapped=getattr(original,'_mm_unwrapped_step',getattr(original,'_mm_furniture_original',original))
            if unwrapped is original:
                break
            original=unwrapped
        self.env.step=original
        with self._settings():
            restore_model(self.env,manifest)
            self.ctrl=ArmController(self.env)
            self.ctrl._semantic_specs=self.specs
            self.ctrl._target_preference=self.target
            self.ctrl._live_planner=self.planner
            self.ctrl._planning_memo=True
            self.planner.ctrl=self.ctrl
            self.ctrl.grasp_assist=False
            if getattr(self,'fastpath',None):
                from .interactive_fastpath import install as install_fastpath
                self.fastpath=install_fastpath(self.env,self.ctrl)
            self.rec=self._recorder_class()(self.env,self.reader,self.ctrl,fixtures=self.fixtures)
        self.rec.render_images = not getattr(self, 'defer_images', False)
        self.rec.terminal_bonus=10.
        self.rec.object_travel=ObservedTravel(self.ctrl,self.specs,self.observer)
        self.rec.component_provider=self._record_components
        self.contact_monitor=ContactMonitor(self.ctrl)
        self.ctx['ctrl']=self.ctrl
        self._model_ref=ReplayModel(manifest)

    def restore(self,checkpoint):
        self._assert_open()
        if checkpoint.get('schema')!=SCHEMA or checkpoint.get('initial_state_id')!=self.initial_state_id:
            raise ValueError('Checkpoint belongs to another initial state/schema')
        from .replay_state import restore_physics,restore_controller,adopt_recorded_colors
        model_ref=checkpoint.get('model_ref')
        if model_ref is not None and model_ref.manifest['binary_sha256']!=self.rec.replay_model['binary_sha256']:
            if adopt_recorded_colors(self.env,model_ref.manifest):
                self.rec.replay_model=model_ref.manifest
                self._model_ref=model_ref
            else:
                self._replace_native_model(model_ref.manifest)
        _restore_fields(self.ctrl,checkpoint['ctrl'],('env','on_step','_live_planner'))
        restore_physics(self.env,checkpoint['physics'])
        if checkpoint.get('g1d_command') is not None:
            self._robot().load_command(self,checkpoint['g1d_command'])
        restore_controller(self.ctrl,checkpoint['physics'])
        _restore_fields(self.planner,checkpoint['planner'],('ctrl','specs','fixtures','history','surface_at','decisions'))
        _restore_fields(self.reader,checkpoint['reader'],('env','fixtures','component_history'))
        _restore_fields(self.reader.component_history,checkpoint['component_history'])
        _restore_fields(self.observer,checkpoint['observer'],('events',))
        _restore_fields(self.rec.object_travel,checkpoint['travel'],('ctrl','observer','position'))
        for i,robot in enumerate(self.env.robots):
            saved=checkpoint['robot_components'][str(i)]
            for name,part in robot.part_controllers.items():
                _restore_fields(part,saved['parts'][name])
            vars(robot).update(deepcopy(saved['recent']))
            if saved['composite'] is not None:
                _restore_fields(robot.composite_controller,saved['composite'])
        for name,attrs in checkpoint['observables'].items():
            _restore_fields(self.env._observables[name],attrs)
        vars(self.env).update(deepcopy(checkpoint['env']))
        self._quality_memory = {}
        vars(self).update(deepcopy(checkpoint['local']))
        if hasattr(self.planner, 'target'):
            self.planner.target = preference(self.planner.target)
        if hasattr(self.ctrl, '_target_preference'):
            self.ctrl._target_preference = preference(self.ctrl._target_preference)
        self.scores = canonical_record(self.scores)
        vars(self.rec).update(checkpoint['recorder'])
        self._history_head=checkpoint['history_head']
        transitions=[]
        head=self._history_head
        while head is not None:
            transitions.append(head.transition)
            head=head.previous
        self.rec.transitions=list(reversed(transitions))
        def rows(head):
            result=[]
            while head is not None:
                result.append(head.transition)
                head=head.previous
            return list(reversed(result))
        self._decision_head=checkpoint['decision_head']
        self.planner.decisions=deepcopy(rows(self._decision_head))
        if checkpoint['active_decision'] is not None:
            self.planner.decisions.append(deepcopy(checkpoint['active_decision']))
        self.observer.events=[deepcopy(e) for t in self.rec.transitions for e in t['physical_events']]
        self.segments=[deepcopy(s) for t in self.rec.transitions for s in t.get('segments_added',[])]
        self.path=([self.rec.transitions[0]['obs']['state'][8:10].tolist()] if self.rec.transitions else
            [self.rec._pending_obs['state'][8:10].tolist()]) + [t['next_obs']['state'][8:10].tolist() for t in self.rec.transitions]
        self.quality_events=[]
        for t in self.rec.transitions:
            self.quality_events.extend(deepcopy(t.get('quality_events_added',[])))
        self.quality_events.extend(deepcopy(self.boundary_events))
        np.random.set_state(checkpoint['np_random'])
        random.setstate(checkpoint['python_random'])
        if checkpoint['env_rng'] is not None:
            self.env.rng.bit_generator.state=deepcopy(checkpoint['env_rng'])
        self.np_random.bit_generator.state=deepcopy(checkpoint['gym_rng'])
        self.action_space.np_random.bit_generator.state=deepcopy(checkpoint['action_rng'])
        self.contact_monitor.active=False
        self.contact_monitor.frame={}
        self._no_assist()
        return self._observation(),self._info()

    def export(self,output_path):
        """Atomically export the selected continuous prefix, preserving replay."""
        self._assert_open()
        from .trajectory_schema import component_arrays,aligned_next_states
        from .collection_schedule import atomic_manifest
        from .replay_state import file_sha256
        destination=Path(output_path)
        directory=destination.parent if destination.suffix=='.npz' else destination
        directory.mkdir(parents=True,exist_ok=True)
        raw=destination if destination.suffix=='.npz' else directory/'trajectory.npz'
        if raw.exists():
            raise FileExistsError('Exported branch already exists: '+str(raw))
        tr=self.rec.transitions
        from .runtime import provenance
        from .collection_contract import manifest_digest
        with self._settings():
            execution_provenance=provenance()
        metadata=dict(schema=SCHEMA,job_id=manifest_digest(dict(request=self.request,initial_state_id=self.initial_state_id,frames=len(tr))),
            provenance=execution_provenance,request=self.request,frames=len(tr),status='completed',success=self._terminated,
            terminated=self._terminated,truncated=not self._terminated,end_reason=self.end_reason or 'manual_save',
            initial_state_id=self.initial_state_id,initial_snapshot=self.initial_snapshot,room_identity=self.room_identity,
            info=dict(assets_used=self.ctx['assets_used'],segments=self.segments,
                lang_goal=self.env.get_ep_meta().get('lang','Tidy the kitchen'),
                per_obj_inside=[self.states[o['name']]['home'] for o in self.ctx['tidy']]),
            semantic_objects=self.specs,initial_components=self.initial_components,
            evaluation_geom_entities={self.env.sim.model.geom_id2name(i) or '':
                next((n for n in self.specs if (self.env.sim.model.body_id2name(int(self.env.sim.model.geom_bodyid[i])) or '').startswith(n+'_')),
                     self.env.sim.model.body_id2name(int(self.env.sim.model.geom_bodyid[i])) or '')
                for i in range(self.env.sim.model.ngeom)},
            initial_component_states=getattr(self, '_initial_component_states', None),
            preference_scoring=self.preference_scoring,
            contact_response_schema='mm-human-contact-response/1',
            contact_responses=sorted({t.get('contact_response', 'strict') for t in tr}),
            decisions=self.planner.decisions if self.guidance_enabled else [],
            physical_events=self.observer.events,boundary_events=self.boundary_events,object_travel=self.rec.object_travel.summary({n:s['home'] for n,s in self.states.items()}),
            quality=self.quality,normal_behavior=self.quality['normal_behavior'],
            quality_review_required=self.quality.get('policy')!='annotate_v2',
            accepted=bool(self._terminated),acceptance_rule='task_success/1',
            fastpath=getattr(self,'fastpath',None),
            posterior=None,ambiguous=True,posterior_reason='calibration_required',source='interactive_no_assist',
            control_hz=int(round(getattr(self.env, "control_freq", 20))),control_action_dtype='float32',guidance_enabled=self.guidance_enabled,grasp_assist=False,
            robot=getattr(self,'robot','PandaOmron'),source_identity=getattr(self,'source_identity',None))
        notes = self._robot().dataset_notes()
        if notes is not None:
            metadata['robot_notes']=notes
        if tr:
            from .replay_state import externalize_model
            replay_model=externalize_model(self.rec.replay_model,directory)
            arrays=component_arrays(tr,replay_model=replay_model,control_action_dtype='float32')
            if 'binary_artifact' in replay_model:
                metadata.setdefault('artifacts',{})['replay_model']=replay_model['binary_artifact']
            deferred = getattr(self, 'defer_images', False)
            extra = tuple(self._robot().export_fields)
            for name in ('image','wrist_image','state','priv','collide','collide_mm')+extra:
                if deferred and name in ('image','wrist_image','right_wrist_image','left_wrist_image'):
                    continue
                arrays[name]=np.stack([t['obs'][name] for t in tr])
                arrays['final_'+name]=self.rec.final_obs[name]
            metadata['images'] = (dict(status='deferred', backfill='python -m scripts.backfill_images <job_dir>',
                                       source='replay_states (mjSTATE_INTEGRATION), bit-identical re-render')
                                  if deferred else dict(status='recorded'))
            arrays.update(action=np.stack([t['action'] for t in tr]),
                rl_sparse_reward=np.asarray([t['reward'] for t in tr],np.float32),
                done=np.asarray([t['done'] for t in tr],bool),
                terminated=np.asarray([t['terminated'] for t in tr],bool),
                truncated=np.asarray([t['truncated'] for t in tr],bool),
                next_state=aligned_next_states(arrays['state'],arrays['final_state'],dim=self._robot().state_dim(arrays)),
                n_tidy=np.array(len(self.specs)),
                target_preference=np.array(self.target),success=np.array(self._terminated),
                observation_geometry=np.array(self.rec.observation_geometry),
                contact_response=np.array([t.get('contact_response', 'strict') for t in tr]),
                physical_events_json=np.array([json.dumps(jsonable(t['physical_events'])) for t in tr]),
                quality_json=np.array([json.dumps(jsonable(t['quality'])) for t in tr]))
            arrays['evaluation_contacts_json'] = np.array([json.dumps(jsonable(t.get('evaluation_contacts'))) for t in tr])
            arrays['preference_evidence_json'] = np.array([
                json.dumps(jsonable(t.get('preference_evidence')), allow_nan=False) for t in tr])
            from .interactive_quality import export_arrays,summary
            annotation=export_arrays(tr,arrays['state'],arrays['action'])
            arrays.update(annotation)
            metadata['frame_flags']=summary(annotation)
            metadata['control_sources']={str(k):int(v) for k,v in zip(*np.unique(annotation['control_source'],return_counts=True))}
            arrays['terminated'][-1]=self._terminated
            arrays['truncated'][-1]=not self._terminated
            dedupe_replay_steps(arrays)
            arrays['segment_id']=np.full(len(tr),-1,np.int32)
            for i,segment in enumerate(self.segments):
                arrays['segment_id'][segment['t0']:segment['t1']]=i
            tmp=raw.with_suffix('.tmp')
            with tmp.open('xb') as stream:
                write_npz(stream,arrays)
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(raw)
            metadata.setdefault('artifacts',{})['trajectory']=dict(relative_path=raw.name,sha256=file_sha256(raw),bytes=raw.stat().st_size)
        manifest=directory/('manifest.json' if destination.suffix!='.npz' else destination.stem+'.json')
        atomic_manifest(manifest,jsonable(metadata))
        return jsonable(dict(metadata,raw_path=str(raw) if tr else None,manifest_path=str(manifest)))

    def close(self):
        if self._view is not None:
            self._view.close()
            self._view=None
        if not self._closed and self.ctx is not None:
            try:
                if hasattr(self,'rec'):
                    self.rec.close()
            finally:
                self.ctx['env'].close()
                self.ctx=None
                self._closed=True
