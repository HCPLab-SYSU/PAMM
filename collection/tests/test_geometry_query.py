from types import SimpleNamespace
from pamm.geometry_query import named_geometries, cached_query, geometry_queries


class Model:
    def __init__(self,names):self.names=names;self.ngeom=len(names);self.calls=0
    def geom_id2name(self,i):self.calls+=1;return self.names[i]


def test_topology_bound_to_model_and_exact_prefix():
    env=SimpleNamespace(sim=SimpleNamespace(model=Model(['o1_a','o10_a',None])))
    assert named_geometries(env,'o1_')=={0}
    assert named_geometries(env,'o1_')=={0} and env.sim.model.calls==3
    env.sim.model=Model(['floor','o1_b'])
    assert named_geometries(env,'o1_')=={1}


def test_live_results_never_cached_across_query_boundaries_or_rewind():
    env=SimpleNamespace();pos=[1]
    query=lambda: cached_query(env,'position',lambda:pos[0])
    with geometry_queries(env):
        assert query()==1
        # Nested batches own their state and do not poison the outer batch.
        pos[0]=2
        with geometry_queries(env):assert query()==2
        assert query()==1
    assert query()==2
    pos[0]=0
    with geometry_queries(env):assert query()==0


def test_exception_removes_batch_cache():
    env=SimpleNamespace()
    try:
        with geometry_queries(env):raise ValueError()
    except ValueError:pass
    assert env._mm_geometry_queries is None


def test_contact_pruning_preserves_order_and_refreshes_next_step():
    import numpy as np
    from pamm.geometry_query import object_contacts
    contacts=np.rec.array([(0,2,-.001),(1,2,-.002),(3,0,.003)],
        dtype=[('geom1','i4'),('geom2','i4'),('dist','f8')])
    model=Model(['o1_a','o10_a','floor','gripper0_a'])
    data=SimpleNamespace(ncon=3,_data=SimpleNamespace(contact=contacts))
    env=SimpleNamespace(sim=SimpleNamespace(model=model,data=data))
    with geometry_queries(env):
        chosen=object_contacts(env,'o1_')
        assert [float(c.dist) for c in chosen]==[-.001,.003]
        assert object_contacts(env,'o1_') is chosen
    contacts[0].geom1=1
    with geometry_queries(env):
        assert [float(c.dist) for c in object_contacts(env,'o1_')]==[.003]


def test_barrier_pruning_preserves_conservative_cylinder_bounds():
    import numpy as np
    from pamm.support_relations import annotate_barriers
    model=SimpleNamespace(ngeom=1,geom_contype=[1],geom_conaffinity=[1],
        geom_id2name=lambda i:'counter_cylinder',geom_type=np.array([5]),
        geom_size=np.array([[.1,.5,0.]]),geom_rbound=np.array([np.hypot(.1,.5)]))
    rotation=np.array([[0,0,1],[1,0,0],[0,1,0.]])
    data=SimpleNamespace(geom_xpos=np.array([[0.,0.,1.03]]),geom_xmat=np.array([rotation.reshape(-1)]))
    env=SimpleNamespace(sim=SimpleNamespace(model=model,data=data),fixtures={'counter':object()})
    states={n:dict(pos=pos,support='fixture:counter',support_z=1.) for n,pos in
        [('a',[.58,-.3,1.]),('b',[.58,.3,1.])]}
    annotate_barriers(env,states)
    assert states['a']['blocked_peers']==['b']
    data.geom_xpos[0,0]=-2.
    annotate_barriers(env,states)
    assert states['a']['blocked_peers']==[]
