"""Bounded preview rendering from copied state, independent of control ticks."""
import threading
import time


class LatestPreview:
    def __init__(self, renderer_factory, publish):
        self.factory, self.publish = renderer_factory, publish
        self.condition = threading.Condition()
        self.pending = None
        self.stopping = False
        self.error = None
        self.last_seconds = 0.
        self.rendered = 0
        self.thread = threading.Thread(target=self._run, name='human-preview', daemon=True)
        self.thread.start()

    def submit(self, snapshot):
        with self.condition:
            if not self.stopping:
                self.pending = snapshot
                self.condition.notify()

    def _run(self):
        renderer = None
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopping or self.pending is not None)
                    if self.stopping:
                        return
                    snapshot, self.pending = self.pending, None
                if renderer is None:
                    renderer = self.factory()
                started = time.monotonic()
                self.publish(renderer.render(snapshot))
                self.last_seconds = time.monotonic()-started
                self.rendered += 1
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
        finally:
            if renderer is not None:
                renderer.close()

    def close(self):
        with self.condition:
            self.stopping = True
            self.pending = None
            self.condition.notify()
        self.thread.join(timeout=10.)


class NativePreview:
    def __init__(self):
        self.key = None
        self.view = None
        from .interactive_camera import SideCamera
        self.side = SideCamera()

    def render(self, snapshot):
        import mujoco
        from robosuite.utils.binding_utils import MjSim
        from .observation_view import ObservationView
        from .replay_state import load_native_model
        from collection.scripts.teleop_server import encode_views
        from pamm.scene_setup import CAM_BASE, CAM_WRIST
        manifest = snapshot['model']
        if self.key != manifest['binary_sha256']:
            self.close()
            self.view = ObservationView(MjSim(load_native_model(manifest)))
            self.key = manifest['binary_sha256']
        sim = self.view.sim
        mujoco.mj_setState(sim.model._model, sim.data._data, snapshot['state'], mujoco.mjtState.mjSTATE_INTEGRATION)
        sim.forward()
        size = snapshot['size']
        views = {name:self.view.render(size,size,cam) for name,cam in [('base',CAM_BASE),('wrist',CAM_WRIST)]}
        views['top'] = self.view.render_top(size,snapshot['bounds'])
        if snapshot.get('interaction'):
            status = snapshot['status']
            pose = self.side.resolve(snapshot['interaction'], status.get('view', {}),
                                     branch=status.get('branch_id'), step=status.get('step', 0))
            if pose is not None:
                views['side'] = self.view.render_side(size, pose)
        return dict(type='frame',**encode_views(views),status=snapshot['status'],live=snapshot.get('live'))

    def close(self):
        if self.view is not None:
            self.view.close()
            self.view = None
