import numpy as np
from pamm.base_tracking import line_command
from pamm.collision_nav import ROUTE_MARGIN


def test_along_line_speed_is_bounded_and_lateral_error_corrected():
    start=np.array([2.158407727449833,-3.8098758974773466])
    goal=np.array([1.6899944901603705,-1.4999944534501748])
    direction=(goal-start)/np.linalg.norm(goal-start)
    side=np.array([-direction[1],direction[0]])
    current=start+.5*direction+.03*side
    command=line_command(start,goal,current,3.,.6)
    np.testing.assert_allclose(np.dot(command,direction),.6)
    np.testing.assert_allclose(np.dot(command,side),-.6*.03/ROUTE_MARGIN)


def test_final_approach_decelerates_and_overshoot_returns_to_goal():
    np.testing.assert_allclose(line_command([0,0],[1,0],[.99,0],3.,.6),[.03,0])
    assert line_command([0,0],[1,0],[1.02,0],3.,.6)[0]<0
    np.testing.assert_allclose(line_command([1,0],[1,0],[1,0],3.,.6),[0,0])
