"""Capture native transitions for scripted and interactive collection."""
from __future__ import annotations
import numpy as np
from .motion_primitives import ArmController


class ExpertRecorder:
    """Record observations and actions at each native control step."""

    def __init__(self, env, reader, ctrl: ArmController, fixtures=None, terminal_bonus=10.0):
        self.env = env
        self.reader = reader
        self.ctrl = ctrl
        self.fixtures = fixtures or {}
        self.transitions = []
        self.initial_components = reader.raw_components()
        if hasattr(ctrl, '_furniture_watch'):
            ctrl._furniture_watch.update(reference={}, touched=[], non_task_touched=[],
                                        support_bodies={}, settling={}, latch=None, step=None)
        self.terminal_bonus = terminal_bonus
        self._terminal_awarded = False
        ctrl.on_step = self._on_step
        # Pair each command with the observation captured before its control step.
        self._pending_obs = self._obs()
        self.final_obs = None
        from .replay_state import snapshot, model_manifest
        self._pending_replay = snapshot(ctrl)
        self.replay_model = model_manifest(env)
        self._step_replay = None
        self._step_obs = None
        self.checkpoint_callback = None
        from .object_travel import ObjectTravel
        self.object_travel = ObjectTravel(ctrl, getattr(ctrl, '_semantic_specs', {}))
        original_step = getattr(env.step, '_mm_unwrapped_step', env.step)
        def record_step_input(action, *args, **kwargs):
            if ctrl.on_step is not None:
                self.object_travel.before()
                self._step_replay = snapshot(ctrl)
                self._step_obs = (self._pending_obs if np.array_equal(
                    self._step_replay['state'], self._pending_replay['state']) else self._obs())
            return original_step(action, *args, **kwargs)
        record_step_input._mm_unwrapped_step = original_step
        env.step = record_step_input

    def _on_step(self, action):
        from .replay_state import snapshot
        replay_after = snapshot(self.ctrl)
        next_obs = self._obs()
        provider = getattr(self, 'component_provider', None)
        components = provider() if provider is not None else self.reader.raw_components()
        travel = self.object_travel.after()
        done = components.get('subcomponents', {}).get('all_stable_home') is True
        terminal_event = 0.0
        if done and not self._terminal_awarded:
            terminal_event = self.terminal_bonus
            self._terminal_awarded = True
        from .furniture_guard import frame_evidence
        from .transport_hold import frame_evidence as transport_evidence
        self.transitions.append({
            "obs": self._step_obs if self._step_obs is not None else self._pending_obs,
            "next_obs": next_obs,
            "action": np.asarray(action, dtype=np.float32),
            "replay_action": np.array(action, dtype=np.float64, copy=True),
            "reward_components": components,
            "terminal_event": float(terminal_event),
            "schema_version": "mm-collection/1.1",
            "request_id": getattr(self.ctrl, '_active_decision_id', None),
            "motion_phase": list(getattr(self.ctrl, '_motion_stack', [])),
            "object_travel": travel,
            "navigation_id": (getattr(self.ctrl, '_navigation_active', None) or {}).get('navigation_id'),
            "furniture": frame_evidence(self.ctrl),
            "transport": transport_evidence(self.ctrl),
            "replay_before": self._pending_replay,
            "replay_step_before": self._step_replay,
            "replay_after": replay_after,
            "replay_model": self.replay_model,
            "done": bool(done),                            # 同上, 不移
        })
        self._pending_obs = next_obs
        self.final_obs = self._pending_obs
        self._pending_replay = replay_after
        self._step_replay = None
        self._step_obs = None
        if self.checkpoint_callback is not None:
            self.checkpoint_callback()

    def _obs(self):
        raise NotImplementedError
