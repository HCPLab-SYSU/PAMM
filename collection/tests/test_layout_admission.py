"""Check the admission sequence with deterministic motion and geometry probes."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np

from pamm.scene_placement import _arrange_reachable_scene


class AdmissionSpaceTest(unittest.TestCase):
    def run_admission(self, lose_space_at_end=False):
        addresses = {'a': 0, 'b': 7}
        qpos = np.zeros(14)
        qpos[2], qpos[7], qpos[9] = 1., 2., 1.
        specs = {n: dict(name=n, asset=n) for n in addresses}
        sim = SimpleNamespace(data=SimpleNamespace(qpos=qpos, qvel=np.zeros(12)),
            model=SimpleNamespace(body_jntadr=[0, 1], jnt_dofadr=[0, 6]), forward=lambda: None)
        env = SimpleNamespace(sim=sim, objects=list(specs), _spec={}, obj_body_id={'a':0,'b':1})
        def pos(body):
            adr = addresses[body.removesuffix('_main')]
            return qpos[adr:adr+3].copy()
        ctrl = SimpleNamespace(env=env, obj_pos=pos, _semantic_specs=specs,
            _obj_qadr=lambda body: addresses[body.removesuffix('_main')])
        def bounds(_, name):
            return pos(name)[:2] + np.array([[-.05,-.05],[.05,.05]])
        class Sampler:
            diagnostics, stand_cache_hits = {}, 0
            def proposals(self, name, *args, **kwargs):
                for x in ([0., .5, 1.] if name == 'a' else [2.]):
                    xy = np.array([x, 0.])
                    yield xy, xy + np.array([[-.05,-.05],[.05,.05]]), [xy+[0.,-1.]], 'table'
        physical_calls = []
        def approach(_, body, stand):
            physical_calls.append((body, pos(body).copy()))
            if lose_space_at_end:
                if body == 'b_main':
                    qpos[7] = 10.  # A final physical state differs from packing.
                return dict(ok=True)
            return dict(ok=body != 'a_main' or pos(body)[0] == 1.)
        def stages(_, specs, preference, name, mates, positions, *args, **kwargs):
            if positions['a'][0] == .5 or positions['b'][0] == 10.:
                return []
            return [dict(target=np.array([3.,0.,1.]), gain=.5)]
        with ExitStack() as stack:
            for target, options in [
                ('scene_placement.clear_initial_turning_space', dict(return_value={'ok':True})),
                ('scene_placement.LayoutSampler', dict(return_value=Sampler())),
                ('scene_placement.object_bounds', dict(side_effect=bounds)),
                ('scene_placement.verify_approach', dict(side_effect=approach)),
                ('stage_semantics.are_mates', dict(side_effect=lambda specs,p,a,b:a!=b)),
                ('stage_preflight.stage_targets', dict(side_effect=stages))]:
                stack.enter_context(patch('pamm.'+target, **options))
            result = _arrange_reachable_scene(env, ctrl, list(specs.values()), ('F','C'), lambda xy:'table')
        return result, physical_calls

    def test_reposition_keeps_reserved_space_before_motion_preview(self):
        (ok, evidence), calls = self.run_admission()
        self.assertTrue(ok)
        self.assertEqual(evidence['objects']['a']['xy'], [1.,0.])
        self.assertFalse(any(body == 'a_main' and pos[0] == .5 for body, pos in calls))
        self.assertEqual(evidence['objects']['a']['resample_stage_rejections'][0]['xy'], [.5,0.])

    def test_final_actual_positions_must_still_have_stage_space(self):
        (ok, evidence), _ = self.run_admission(lose_space_at_end=True)
        self.assertFalse(ok)
        self.assertEqual(evidence['reason'], 'required_stage_space_lost_during_physical_admission')


if __name__ == '__main__':
    unittest.main()
