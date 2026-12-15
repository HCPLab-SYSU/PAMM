"""Fresh observation geometry without changing live dynamics or controller inputs."""
import numpy as np

CAM_BASE = 'robot0_agentview_left'
CAM_WRIST = 'robot0_eye_in_hand'
GEOMETRY_SCHEMA = 'integration_state_fresh_view/1'


class ObservationView:
    def __init__(self, source):
        import mujoco
        from robosuite.utils.binding_utils import MjSim
        self.sim = MjSim(source.model._model)
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(source.model._model,self.spec))
        self.renderer = None

    def refresh(self, source):
        import mujoco
        model = source.model._model
        mujoco.mj_getState(model,source.data._data,self.state,self.spec)
        mujoco.mj_setState(model,self.sim.data._data,self.state,self.spec)
        # mj_step ends after integration; xpos/camera caches may describe the
        # previous 2ms substep. Forward only this independent MjData instance.
        self.sim.forward()
        return self.sim.data

    def render(self, width, height, camera_name):
        import mujoco
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.sim.model._model,height=height,width=width)
            self.options = mujoco.MjvOption()
            self.options.geomgroup[0], self.options.geomgroup[1] = 0,1
        self.renderer.update_scene(self.sim.data._data,camera=camera_name,scene_option=self.options)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def render_top(self, size, bounds):
        """North-up orthographic preview; only changes the renderer's cameras.

        Bounds are square and frozen for the room. No model/camera parameters
        are mutated, including the shared model's visual settings.
        """
        import mujoco
        if self.renderer is None:
            self.render(size, size, -1)
        xmin, ymin, xmax, ymax = bounds
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [(xmin+xmax)/2, (ymin+ymax)/2, 0.]
        camera.distance, camera.azimuth, camera.elevation = 8., 90., -90.
        self.renderer.update_scene(self.sim.data._data, camera=camera, scene_option=self.options)
        for eye in self.renderer.scene.camera:
            eye.orthographic = 1
            eye.pos[:] = [(xmin+xmax)/2, (ymin+ymax)/2, 8.]
            eye.forward[:], eye.up[:] = [0., 0., -1.], [0., 1., 0.]
            eye.frustum_top, eye.frustum_bottom = (ymax-ymin)/2, -(ymax-ymin)/2
            # MuJoCo (3.3) takes an orthographic frustum_width as the HALF width:
            # the full width doubled the x extent and squeezed the map sideways,
            # so markers drawn at world coordinates missed the image.
            eye.frustum_center, eye.frustum_width = 0., (xmax-xmin)/2
            eye.frustum_near, eye.frustum_far = .01, 30.
        return self.renderer.render().copy()

    def render_side(self, size, pose):
        """Perspective view on this renderer's copied MjData only."""
        import mujoco
        if self.renderer is None:
            self.render(size, size, -1)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = pose['lookat']
        camera.distance = pose['distance']
        camera.azimuth = pose['azimuth']
        camera.elevation = pose['elevation']
        self.renderer.update_scene(self.sim.data._data, camera=camera, scene_option=self.options)
        return self.renderer.render().copy()
