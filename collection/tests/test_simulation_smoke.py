"""Small integration checks; run with PAMM_RUN_SIM_TESTS=1 in the robocasa env."""
import os
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get("PAMM_RUN_SIM_TESTS") == "1", "requires robocasa assets and EGL")
class SimulationContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        from pamm.scene_setup import inst
        from scripts.collect_v11 import make_item
        from pamm.collection_contract import SceneSeeds, object_seed_for
        ep = json.loads((Path(__file__).parent / 'fixtures' / 'scripted_scene.json').read_text())
        item = make_item(ep, 4, SceneSeeds(365814, object_seed_for(4, 0)), 'F')
        cls.item = item
        tidy = [o for o in ep["objects"] if not o.get("is_distractor")]
        cls.spec = dict(objects=[dict(o, asset=item["obj_assets"][o["name"]]) for o in tidy],
                        conflict_cell=ep["conflict_cell"], active_primitives=ep["active_primitives"])
        cls.env = inst(cls.spec, 365814)
        if cls.env is None:
            raise RuntimeError("simulation fixture could not be created")
        cls.initial_positions = {name: cls.env.sim.data.body_xpos[bid].copy()
                                 for name, bid in cls.env.obj_body_id.items()}

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_preview_restores_physics_goals_clocks_and_callbacks(self):
        from pamm.motion_primitives import ArmController
        from pamm.sim_state import preview_motion
        ctrl = ArmController(self.env)
        calls = []
        ctrl.on_step = calls.append
        qpos, qvel = self.env.sim.data.qpos.copy(), self.env.sim.data.qvel.copy()
        time = self.env.sim.data.time
        timestep = self.env.timestep
        osc = self.env.robots[0].part_controllers["right"]
        goal = None if osc.goal_pos is None else osc.goal_pos.copy()
        with preview_motion(ctrl):
            ctrl.reset_arm()
            target = ctrl.eef() + np.array([.02, 0, .02])
            for _ in range(5):
                ctrl._step(target, grip=-1.)
        np.testing.assert_array_equal(qpos, self.env.sim.data.qpos)
        np.testing.assert_array_equal(qvel, self.env.sim.data.qvel)
        self.assertEqual(time, self.env.sim.data.time)
        self.assertEqual(timestep, self.env.timestep)
        self.assertEqual(calls, [])
        self.assertIsNone(getattr(ctrl, "_rest_eef_base", None))
        if goal is None:
            self.assertIsNone(osc.goal_pos)
        else:
            np.testing.assert_array_equal(goal, osc.goal_pos)
        self.assertEqual(ctrl.on_step, calls.append)

    def test_collision_planning_leaves_live_physics_unchanged(self):
        from pamm.motion_primitives import ArmController
        from pamm.collision_nav import TranslationPlanner
        ctrl = ArmController(self.env)
        qpos, qvel = self.env.sim.data.qpos.copy(), self.env.sim.data.qvel.copy()
        clock = self.env.sim.data.time
        here = ctrl.obj_pos("mobilebase0_base")[:2].copy()
        planner = TranslationPlanner(ctrl, here + [.3, 0])
        planner.exact_clear(here + [.3, 0])
        np.testing.assert_array_equal(qpos, self.env.sim.data.qpos)
        np.testing.assert_array_equal(qvel, self.env.sim.data.qvel)
        self.assertEqual(clock, self.env.sim.data.time)
        self.assertTrue(planner.grid.any())

    def test_full_replay_checkpoint_roundtrip(self):
        from pamm.motion_primitives import ArmController
        from pamm.replay_state import snapshot, restore_physics
        ctrl = ArmController(self.env)
        checkpoint = snapshot(ctrl)
        self.env.sim.data.qpos[ctrl.bf] += .01
        self.env.sim.forward()
        restore_physics(self.env, checkpoint)
        restored = snapshot(ctrl)
        np.testing.assert_allclose(restored["state"], checkpoint["state"], atol=1e-12)

    def test_environment_success_uses_shared_home_state(self):
        from unittest.mock import patch
        from pamm.home_status import HomeStatus
        with patch("pamm.home_status.evaluate_home", return_value=HomeStatus("true", "test")):
            self.assertTrue(self.env._check_success())
        with patch("pamm.home_status.evaluate_home", return_value=HomeStatus("uncertain", "test")):
            self.assertFalse(self.env._check_success())

    def test_replay_model_keeps_runtime_cameras_and_limits(self):
        import mujoco
        from pamm.replay_state import model_manifest, load_native_model
        model = self.env.sim.model._model
        saved = model_manifest(self.env)
        reconstructed = load_native_model(saved)
        self.assertEqual(reconstructed.nq, model.nq)
        self.assertEqual(reconstructed.ncam, model.ncam)
        self.assertGreaterEqual(mujoco.mj_name2id(reconstructed, mujoco.mjtObj.mjOBJ_CAMERA,
                                               "robot0_agentview_left"), 0)
        np.testing.assert_allclose(reconstructed.jnt_range, model.jnt_range, atol=1e-5)

    def test_native_restore_preserves_admission_identity(self):
        from pamm.motion_primitives import ArmController
        from pamm.admitted_pose import model_identity
        from pamm.replay_state import model_manifest, restore_model, model_source_xml
        saved = model_manifest(self.env)
        before = model_identity(ArmController(self.env))
        restore_model(self.env, saved)
        self.assertEqual(model_identity(ArmController(self.env)), before)
        self.assertEqual(model_source_xml(self.env), saved['xml'])

    def test_mujoco_floor_contact_normal_supports_box(self):
        import mujoco
        from pamm.home_status import supports_object
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
            '<body pos="0 0 .049"><freejoint/><geom type="box" size=".05 .05 .05" mass="1"/>'
            '</body></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertGreater(data.ncon, 0)
        self.assertTrue(all(supports_object(c, {1}) for c in data.contact[:data.ncon]))
        self.assertFalse(any(supports_object(c, {0}) for c in data.contact[:data.ncon]))

    def test_round_tray_rejects_empty_bounding_box_corners(self):
        import mujoco
        from types import SimpleNamespace
        from robosuite.utils.binding_utils import MjSim
        from pamm.tray_geometry import floor_supported
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="c_tray_main">'
            '<geom name="c_tray_floor" type="cylinder" size=".2 .01"/>'
            '</body></worldbody></mujoco>')
        sim = MjSim(model)
        sim.forward()
        env = SimpleNamespace(sim=sim, obj_body_id={"c_tray": 1})
        self.assertTrue(floor_supported(env, [[-.05, -.05], [.05, .05]]))
        self.assertFalse(floor_supported(env, [[.12, .12], [.18, .18]]))
        outline = np.array([[.16, .02], [.18, 0], [0, -.18], [-.02, -.16]])
        envelope = np.array([outline.min(0), outline.max(0)])
        self.assertFalse(floor_supported(env, envelope))
        self.assertTrue(floor_supported(env, envelope, outline=outline))

    def test_control_sequence_repeats_after_checkpoint_restore(self):
        from pamm.motion_primitives import ArmController
        from pamm.replay_state import snapshot, restore_physics, restore_controller
        from pamm.sim_state import preview_motion
        ctrl = ArmController(self.env)
        with preview_motion(ctrl):
            ctrl.reset_arm()
            initial = snapshot(ctrl)
            target = ctrl.eef() + np.array([.005, 0, .005])
            for _ in range(3):
                ctrl._step(target, grip=-1.)
            expected = snapshot(ctrl)
            restore_physics(self.env, initial)
            self.assertEqual(restore_controller(ctrl, initial), [])
            for _ in range(3):
                ctrl._step(target, grip=-1.)
            actual = snapshot(ctrl)
            np.testing.assert_allclose(actual["state"], expected["state"], rtol=0, atol=1e-9)

    def test_base_jacobian_does_not_change_full_integration_state(self):
        import mujoco
        from pamm.motion_primitives import ArmController
        from pamm.replay_state import snapshot
        ctrl = ArmController(self.env)
        before = snapshot(ctrl)['state']
        measured = ctrl._base_jac()
        np.testing.assert_array_equal(snapshot(ctrl)['state'], before)
        model,data=self.env.sim.model,self.env.sim.data
        jac=np.zeros((3,model.nv))
        mujoco.mj_jacBody(model._model,data._data,jac,None,model.body_name2id('mobilebase0_base'))
        joints=[int(np.flatnonzero(model.jnt_qposadr == q)[0]) for q in (ctrl.bf,ctrl.bs)]
        np.testing.assert_allclose(measured,jac[:2,model.jnt_dofadr[joints]],atol=1e-10)

    def test_rotated_planning_pose_preserves_world_base_centre(self):
        from pamm.motion_primitives import ArmController
        from pamm.collision_nav import TranslationPlanner
        ctrl = ArmController(self.env)
        here = ctrl.obj_pos("mobilebase0_base")[:2].copy()
        planner = TranslationPlanner(ctrl, here + [.3, 0], yaw_offset=np.pi/2)
        planner.exact_clear(here)
        bid = self.env.sim.model.body_name2id("mobilebase0_base")
        np.testing.assert_allclose(planner.fk.xpos[bid, :2], here, atol=1e-7)

    def test_preparation_pose_matches_requested_world_position_and_yaw(self):
        from pamm.motion_primitives import ArmController
        from pamm.collision_nav import TranslationPlanner
        ctrl = ArmController(self.env)
        here = ctrl.obj_pos("mobilebase0_base")[:2].copy()
        prep = here + [.3, -.2]
        before = self.env.sim.data.qpos.copy()
        planner = TranslationPlanner(ctrl, here, yaw_offset=1.2, at_xy=prep)
        planner.exact_clear(prep)
        bid = self.env.sim.model.body_name2id("mobilebase0_base")
        np.testing.assert_allclose(planner.fk.xpos[bid, :2], prep, atol=1e-7)
        np.testing.assert_array_equal(self.env.sim.data.qpos, before)

    def test_failed_reset_closes_partially_created_environment(self):
        from unittest.mock import Mock, patch
        import pamm.scene_setup as CD
        failed = Mock()
        failed.reset.side_effect = RuntimeError("failed reset")
        with patch.object(CD, "create_env", return_value=failed):
            self.assertIsNone(CD.inst(self.spec, 365814))
        failed.close.assert_called_once_with()

    def test_base_guard_includes_stools_and_drawer_interiors(self):
        from types import SimpleNamespace
        from pamm.motion_primitives import ArmController
        names = ["mobilebase0_collision", "stool_1_leg", "stack_1_inner_bottom"]
        contacts = [SimpleNamespace(geom1=0, geom2=1, dist=-.02),
                    SimpleNamespace(geom1=0, geom2=2, dist=-.03)]
        ctrl = object.__new__(ArmController)
        ctrl._base_geom_ids = {0}
        ctrl.env = SimpleNamespace(sim=SimpleNamespace(
            model=SimpleNamespace(geom_id2name=lambda i: names[i]),
            data=SimpleNamespace(ncon=2, contact=contacts)))
        self.assertEqual(ctrl.base_body_penetration(), -.03)
        self.assertEqual(ctrl.base_body_penetration(skip_inner=True), -.02)

    def test_cancelled_scene_approach_restores_environment_and_step_method(self):
        from unittest.mock import patch
        from pamm.motion_primitives import ArmController
        from pamm.scene_placement import verify_approach
        ctrl = ArmController(self.env)
        calls = []
        ctrl.on_step = calls.append
        qpos, qvel = self.env.sim.data.qpos.copy(), self.env.sim.data.qvel.copy()
        clock = self.env.sim.data.time
        original_step = self.env.step

        def bounded_navigation(*args, **kwargs):
            for _ in range(3):
                ctrl._step(ctrl.eef() + np.array([0.01, 0, 0]), grip=-1.0)
            return True, 0.0

        with patch.object(ctrl, "nav_to_xy", side_effect=bounded_navigation):
            result = verify_approach(ctrl, self.spec["objects"][0]["name"] + "_main",
                                     ctrl.obj_pos("mobilebase0_base")[:2], max_steps=1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "motion_budget")
        self.assertEqual(result["steps"], 1)
        np.testing.assert_array_equal(qpos, self.env.sim.data.qpos)
        np.testing.assert_array_equal(qvel, self.env.sim.data.qvel)
        self.assertEqual(clock, self.env.sim.data.time)
        self.assertEqual(original_step, self.env.step)
        self.assertEqual(calls, [])

    def test_attachment_does_not_overwrite_physical_object_rotation(self):
        from pamm.motion_primitives import ArmController
        from pamm.sim_state import preview_motion
        ctrl = ArmController(self.env)
        body = self.spec["objects"][0]["name"] + "_main"
        with preview_motion(ctrl):
            ctrl._capture_grasp(body)
            adr = ctrl._obj_qadr(body)
            # The contact solver may rotate an object after the grasp was captured.
            quaternion = np.array([0.5, 0.5, 0.5, 0.5])
            self.env.sim.data.qpos[adr + 3:adr + 7] = quaternion
            self.env.sim.forward()
            ctrl._post_step_sticky()
            np.testing.assert_array_equal(self.env.sim.data.qpos[adr + 3:adr + 7], quaternion)

    def test_same_object_retry_cannot_bypass_handoff_guard(self):
        from unittest.mock import patch
        import pamm.scene_setup as CD
        from pamm.motion_primitives import ArmController
        ctrl = ArmController(self.env)
        from test_transition_alignment import one_placement
        name = self.spec["objects"][0]["name"]
        ctrl._live_planner = one_placement(name)
        ctrl._sticky_body = name + "_main"
        homes = {o["name"]: o["home"] for o in self.spec["objects"]}
        callbacks, records = [], []
        with patch('pamm.pick_approach.selected_route', return_value={}), \
                patch.object(CD, "_safe_putdown", return_value=False), patch.object(ctrl, "pick") as pick:
            with self.assertRaises(CD.CarryConflict):
                CD.execute_plan(self.env, ctrl, homes, {},
                                on_action=lambda *args: callbacks.append(args), recs_out=records)
        pick.assert_not_called()
        self.assertEqual(callbacks, [(-1, "recovery", name, "counter")])
        self.assertEqual(records[0]["kind"], "recovery")
        self.assertEqual(records[0]["fail_mode"], "recovery_failed")
        self.assertFalse(records[0]["released"])
        self.assertEqual(records[0]["plan_i"], 0)
        segment = dict(i=-1, kind="recovery", obj=name)
        CD._annotate_recovery_segment(segment, records)
        self.assertEqual(segment["fail_mode"], "recovery_failed")
        self.assertFalse(segment["released"])
        self.assertEqual(segment["reason"], "handoff_held")

    def test_same_seed_is_independent_of_previous_build_count(self):
        from pamm.scene_setup import inst
        from pamm.envs.preference_tidy import PreferenceTidy
        # Compare two resets, not the shared simulation after preceding tests have moved objects.
        expected = self.initial_positions
        PreferenceTidy._ZA_TRIES = {key: 99 for key in PreferenceTidy._ZA_TRIES}
        other = inst(self.spec, 365814)
        self.assertIsNotNone(other)
        try:
            for name, position in expected.items():
                np.testing.assert_allclose(position, other.sim.data.body_xpos[other.obj_body_id[name]], atol=1e-7)
        finally:
            other.close()

    def test_step_limit_survives_recovery_exception_handler(self):
        from unittest.mock import patch
        import pamm.scene_setup as CD
        from pamm.motion_primitives import ArmController
        from pamm.sim_state import preview_motion
        ctrl = ArmController(self.env)
        tidy = self.spec["objects"]
        homes = {o["name"]: o["home"] for o in tidy}
        ctrl._semantic_specs = {o['name']: o for o in tidy}
        ctrl._target_preference = 'F'
        ctx = dict(env=self.env, ctrl=ctrl, tidy=tidy,
                   fixtures={h: CD.home_fx(self.env, h) for h in set(homes.values())},
                   home_of=homes, specs=tidy, assets_used={}, obj_assets=self.item["obj_assets"])

        def retrying_primitive(*args, **kwargs):
            name = tidy[0]["name"]
            kwargs["on_action"](-1, "recovery", name, "counter")
            kwargs["recs_out"].append(dict(i=-1, kind="recovery", obj=name,
                plan_i=0, reason="handoff_held", released=False,
                fail_mode="recovery_interrupted", skipped=False))
            for _ in range(12):
                try:
                    ctrl.open_gripper(1)
                except Exception:
                    pass  # The same recovery pattern used by navigation helpers.

        from pamm.job_progress import JobProgress
        import tempfile
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root, JobProgress(root, chunk_frames=2) as progress, \
                preview_motion(ctrl), patch.object(CD, "IMG_WH", 8), \
                patch.object(CD, "execute_plan", retrying_primitive):
            transitions, ok, info = CD._collect_prepared(ctx, max_steps=3)
            progress.flush()
            saved = json.loads((Path(root)/'partial_checkpoint.json').read_text())
            self.assertEqual(saved['frames'], 3)
            self.assertEqual([(c['start'], c['stop']) for c in saved['chunks']], [(0, 2), (2, 3)])
            with np.load(Path(root)/saved['chunks'][1]['path'], allow_pickle=False) as chunk:
                self.assertEqual(chunk['state'].shape, (1, 20))
        self.assertEqual(len(transitions), 3)
        self.assertFalse(ok)
        self.assertIn("step_cap_3", info["err"])
        segment = info["segments"][0]
        self.assertEqual((segment["t0"], segment["t1"]), (0, 3))
        self.assertEqual(segment["segment_id"], 0)
        self.assertEqual(segment["fail_mode"], "recovery_interrupted")
        self.assertFalse(segment["released"])
        self.assertIn("safely set down", segment["lang"])

    def test_topdown_failure_restores_main_camera_configuration(self):
        from unittest.mock import patch
        from pamm.observation_view import ObservationView
        options = self.env.sim.model._model.vis.global_
        fields = ("orthographic", "fovy", "offwidth", "offheight")
        before = [getattr(options, field) for field in fields]
        view = ObservationView(self.env.sim)
        try:
            with patch("mujoco.Renderer", side_effect=RuntimeError("simulated EGL failure")):
                with self.assertRaisesRegex(RuntimeError, "simulated EGL failure"):
                    view.render_top(200, [0., 0., 4., 4.])
        finally:
            view.close()
        self.assertEqual(before, [getattr(options, field) for field in fields])


if __name__ == "__main__":
    unittest.main()
