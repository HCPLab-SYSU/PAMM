import json
from pathlib import Path
import tempfile
import unittest
from pamm.admission_cache import memoized


class AdmissionCacheTest(unittest.TestCase):
    def test_reuse_is_evidence_not_new_steps_or_success(self):
        for success in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                calls=[]
                def compute():
                    calls.append(True)
                    return dict(ok=success,steps=87,reason=None if success else 'furniture_disturbed')
                first=memoized(tmp,dict(model='a',state='b',controller='c'),compute)
                second=memoized(tmp,dict(model='a',state='b',controller='c'),compute)
                self.assertEqual(len(calls),1)
                self.assertEqual(second['ok'],success)
                self.assertEqual(second['steps'],0)
                self.assertEqual(second['admission_cache']['source_steps'],87)
                self.assertFalse(second['admission_cache']['independent_trial'])
                self.assertEqual(first['reason'],second['reason'])

    def test_changed_state_configuration_or_model_does_not_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def compute():
                calls.append(True)
                return dict(ok=True,steps=10)
            original=dict(model='m',state='s',config='c',stand=[1,2],code='r')
            memoized(tmp,original,compute)
            for key in original:
                memoized(tmp,dict(original,**{key:'changed'}),compute)
            self.assertEqual(len(calls),6)

    def test_corruption_and_nonrestoring_preview_never_grant_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity={'state':'same'}
            memoized(tmp,identity,lambda:dict(ok=True,steps=10))
            file=next(Path(tmp).glob('*.json'))
            entry=json.loads(file.read_text());entry['result']['ok']=False
            file.write_text(json.dumps(entry))
            actual=memoized(tmp,identity,lambda:dict(ok=True,steps=12))
            self.assertFalse(actual['admission_cache']['hit'])
            self.assertEqual(actual['steps'],12)
        with tempfile.TemporaryDirectory() as tmp:
            actual=memoized(tmp,identity,lambda:dict(ok=False,steps=14),lambda:False)
            self.assertFalse(actual['admission_cache']['stored'])
            self.assertEqual(list(Path(tmp).glob('*.json')),[])
