import json
from pamm.scene_preheat import preheat_key, scan_preheated, SimulationClock, SCHEMA


def test_cache_never_substitutes_target_or_version(tmp_path):
    config=dict(seeds=dict(env_seed=3,object_seed=4),target='F',episode={'objects':[{'asset_variant':'A'}]})
    key=preheat_key(config,'revision-a')
    assert key!=preheat_key({**config,'target':'C'},'revision-a')
    assert key!=preheat_key(config,'revision-b')
    assert key!=preheat_key({**config,'guidance':False},'revision-a')
    record=dict(schema=SCHEMA,key=key,revision='revision-a',config=config,status='verified')
    (tmp_path/'good.json').write_text(json.dumps(record))
    (tmp_path/'old.json').write_text(json.dumps(dict(status='verified',key='3_4',config=config)))
    assert list(scan_preheated(tmp_path,'revision-a'))==[key]
    assert not scan_preheated(tmp_path,'revision-b')
    record['config']['target']='S'
    (tmp_path/'good.json').write_text(json.dumps(record))
    assert not scan_preheated(tmp_path,'revision-a')


def test_clock_includes_work_in_frame_budget_and_never_bursts():
    clock=SimulationClock(0.)
    clock.advance(0.,.02,1.)
    assert clock.deadline==.05
    clock.advance(.05,.08,1.)
    assert clock.deadline==.1
    clock.advance(.1,.3,1.)
    assert clock.deadline==.3 and clock.overruns==1
    clock.advance(.3,.31,.5)
    assert abs(clock.deadline-.4)<1e-10
