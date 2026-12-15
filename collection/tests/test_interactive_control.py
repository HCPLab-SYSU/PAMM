import numpy as np
from pamm.interactive_control import bounded_increment, compensate_base


def test_fine_velocity_overcomes_friction_without_changing_direction():
    friction = np.array([250., 250., 250.])
    gain = np.array([1000., 1000., 1500.])
    span = np.array([1., 1., 1.5])
    for angle in (0., .4, 1.465, 2.4):
        c, s = np.cos(angle), np.sin(angle)
        transform = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        for request in ([.125, 0, 0], [-.125, 0, 0], [0, .125, 0], [0, 0, -.125]):
            native = compensate_base(request, transform, friction, gain, span)
            motor_target = transform @ native * span
            # Steady state of the actual velocity actuator and Coulomb friction.
            actual = motor_target - np.sign(motor_target) * friction / gain
            actual[np.abs(motor_target)<1e-9] = 0.
            np.testing.assert_allclose(actual, (transform @ request)*span, atol=1e-12)
        np.testing.assert_array_equal(compensate_base(np.zeros(3), transform, friction, gain, span), 0.)


def test_blocked_target_cannot_wind_up_and_can_retreat():
    error = np.zeros(3)
    for _ in range(1000):
        error += bounded_increment(error, [.0175, 0, 0], .04)
    np.testing.assert_allclose(error, [.04, 0, 0])
    assert np.isclose(bounded_increment(error, [-.01, 0, 0], .04)[0], -.01)
    # An externally displaced hand must not silently redefine its holding goal.
    np.testing.assert_array_equal(bounded_increment([.1, 0, 0], [0, 0, 0], .04), 0.)
