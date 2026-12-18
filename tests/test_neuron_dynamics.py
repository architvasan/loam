"""The testbed: an integrator that does not colour its own output, and a model with a known answer.

These tests matter more than their subject suggests. Everything downstream measures this
simulator's output, so an error here would not look like a bug -- it would look like a finding.
"""

import importlib.util
import math
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parent.parent / 'skills' / 'neuron-dynamics'


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, SKILL / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


integrate = _load('integrate', 'scripts/core/integrate.py')
ml = _load('morris_lecar', 'scripts/adapters/morris_lecar.py')

FAST = {'t_end': 800.0, 'settle': 200.0}


# --- the integrator --------------------------------------------------------------------------

def test_rk4_matches_a_known_solution():
    """y' = -y from y(0)=1 has y(1) = 1/e. RK4 at dt=0.01 should be far better than any
    tolerance a metric cares about."""
    last = None
    for _t, y in integrate.rk4(lambda t, y: [-y[0]], [1.0], 0.0, 1.0, 0.01):
        last = y
    assert last[0] == pytest.approx(math.exp(-1.0), abs=1e-10)


def test_the_time_grid_does_not_drift():
    """t is recomputed from the step index, not accumulated. Accumulating drifts by ~n*eps over
    a long run, and the drift is systematic rather than noise."""
    times = [t for t, _ in integrate.rk4(lambda t, y: [0.0], [0.0], 0.0, 100.0, 0.001)]
    assert times[-1] == pytest.approx(100.0, abs=1e-12)
    assert len(times) == 100001


def test_a_crossing_is_interpolated_not_quantised_to_the_step():
    """A crossing reported at the step where it was noticed is quantised to dt, and the
    quantisation lands directly in interval statistics as variability dt invented."""
    # v(t) = t - 1.5, so it crosses zero at exactly t=1.5, which is off the dt=0.4 grid.
    samples = [(t, [t - 1.5]) for t in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)]
    crossings = integrate.threshold_crossings(samples, threshold=0.0)

    assert len(crossings) == 1
    assert crossings[0] == pytest.approx(1.5, abs=1e-12)


def test_only_crossings_in_the_requested_direction_count():
    samples = [(0.0, [-1.0]), (1.0, [1.0]), (2.0, [-1.0])]
    assert len(integrate.threshold_crossings(samples, rising=True)) == 1
    assert len(integrate.threshold_crossings(samples, rising=False)) == 1


def test_the_refractory_interval_suppresses_a_wobbling_crossing():
    """One excursion that jitters across the threshold must not count as two spikes."""
    samples = [(0.0, [-1.0]), (1.0, [1.0]), (1.5, [-0.1]), (2.0, [1.0]), (3.0, [-1.0])]
    assert len(integrate.threshold_crossings(samples, refractory=0.0)) == 2
    assert len(integrate.threshold_crossings(samples, refractory=5.0)) == 1


def test_blow_up_is_detected():
    assert integrate.max_step_for(lambda t, y: [-y[0]], [1.0], 0.0, 1.0, 0.01)
    assert not integrate.max_step_for(lambda t, y: [y[0] ** 2], [1.0], 0.0, 2.0, 0.1)


# --- the model's ground truth ------------------------------------------------------------

def test_the_cell_is_at_rest_before_current_is_injected():
    """A transient at the front of a trace is indistinguishable from a first spike."""
    p = dict(ml.SETS['class_i'])
    y = ml.rest_state(p, settle=500.0)
    dv, dw = ml._derivative(p, 0.0)(0.0, y)

    assert abs(dv) < 1e-4
    assert abs(dw) < 1e-6


@pytest.mark.parametrize('param_set,below,above', [('class_i', 30.0, 48.0),
                                                   ('class_ii', 60.0, 100.0)])
def test_each_set_is_silent_below_its_threshold_and_fires_above(param_set, below, above):
    assert not ml.simulate(param_set, below, **FAST)['repetitive']
    assert ml.simulate(param_set, above, **FAST)['repetitive']


def test_class_i_sustains_a_low_rate_and_class_ii_does_not():
    """THE ground truth. Class I onset is continuous, so arbitrarily low sustained rates exist;
    Class II jumps to a finite rate and low ones do not occur at any current.

    This is what every metric downstream is being asked to detect, and it is the only reason
    this testbed is worth more than a synthetic example.
    """
    one = ml.simulate('class_i', 40.0, t_end=4000.0)
    two = ml.simulate('class_ii', 89.0, t_end=4000.0)

    assert one['repetitive'] and two['repetitive']
    assert one['steady_rate_hz'] < 3.0
    assert two['steady_rate_hz'] > 8.0


def test_a_transient_spike_is_not_counted_as_repetitive_firing():
    """Counting an onset transient as firing is enough to make a Class II onset look
    continuous, which would destroy the distinction the testbed exists to pose."""
    r = ml.simulate('class_ii', 87.0, t_end=4000.0)

    assert r['n_spikes'] >= 1
    assert not r['repetitive']
    assert r['steady_rate_hz'] is None
    assert r['rate_hz'] > 0.0      # the count-based rate DOES report it -- both are shown


def test_the_two_rates_are_both_reported_because_they_disagree():
    r = ml.simulate('class_i', 45.0, **FAST)
    assert r['rate_hz'] is not None and r['steady_rate_hz'] is not None


def test_a_perturbation_scales_the_named_parameter_only():
    base = ml.simulate('class_i', 45.0, **FAST)
    perturbed = ml.simulate('class_i', 45.0, perturb={'gK': 0.8}, **FAST)

    assert perturbed['perturb'] == {'gK': 0.8}
    # Spike COUNT is too coarse to show a 20% conductance change over a short window -- it was
    # equal here. Spike times are the finer witness that the parameter was actually used, which
    # is what this test is for; asserting on the count would have been asserting on luck.
    assert perturbed['spike_times'] != base['spike_times']
    assert ml.simulate('class_i', 45.0, perturb={'gK': 0.5},
                       **FAST)['n_spikes'] != base['n_spikes']


def test_perturbing_something_that_is_not_a_parameter_is_refused():
    with pytest.raises(KeyError):
        ml.simulate('class_i', 45.0, perturb={'not_a_parameter': 0.5}, **FAST)
    with pytest.raises(KeyError):
        ml.simulate('class_i', 45.0, perturb={'_class': 0.5}, **FAST)


def test_the_same_inputs_give_the_same_spikes():
    """Deterministic, so any variation downstream comes from what was varied on purpose."""
    a = ml.simulate('class_i', 45.0, **FAST)
    b = ml.simulate('class_i', 45.0, **FAST)
    assert a['spike_times'] == b['spike_times']


def test_the_reported_class_comes_from_the_parameter_set_not_the_output():
    """Ground truth must be an input, never inferred from the run being scored."""
    assert ml.simulate('class_i', 45.0, **FAST)['true_class'] == 'I'
    assert ml.simulate('class_ii', 95.0, **FAST)['true_class'] == 'II'


def test_halving_the_step_barely_moves_the_reported_rate():
    """The check that speaks to the quantity actually reported, rather than to blow-up."""
    coarse = ml.simulate('class_i', 45.0, dt=0.05, t_end=2000.0)
    fine = ml.simulate('class_i', 45.0, dt=0.025, t_end=2000.0)
    assert fine['steady_rate_hz'] == pytest.approx(coarse['steady_rate_hz'], rel=0.02)


def test_cli_requires_a_current_or_a_sweep():
    assert ml.main(['--set', 'class_i']) == 2
    assert ml.main(['--set', 'class_i', '--current', '45', '--t-end', '400']) == 0
    assert ml.main(['--set', 'class_i', '--current', '45', '--perturb', 'nope=2',
                    '--t-end', '400']) == 2
