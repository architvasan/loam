"""Fixed-step RK4 and event detection. Field-agnostic, stdlib only, no numpy.

Knows nothing about what it is integrating. It exists so a model file contains a model and
nothing else, and so the testbed has no dependency to install before it runs.

Two choices worth naming, because both are places a quiet wrong answer could come from:

**Fixed step, not adaptive.** An adaptive integrator varies its step with the dynamics, which
means two runs of the same system at different parameters are integrated differently -- and any
metric computed from the output then partly measures the integrator. For comparing runs, which
is the entire point here, a fixed step is the honest choice. The cost is that the step must be
small enough for the stiffest run in a sweep, and `max_step_for` is how a caller checks rather
than assumes.

**Events found by interpolation, not by sampling.** A threshold crossing reported at the step
where it was noticed is quantised to the step size, and the quantisation lands directly in
inter-event interval statistics -- it would show up as variability that is an artifact of dt.
Linear interpolation between the bracketing samples removes the leading term of that.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence


def rk4(f: Callable[[float, Sequence[float]], Sequence[float]],
        y0: Sequence[float], t0: float, t1: float, dt: float):
    """Integrate y' = f(t, y) from t0 to t1. Yields (t, y) at every step, including t0.

    A generator so a long run can be reduced on the fly -- the caller that only wants event
    times never materialises the trace, which is what keeps this usable for a parameter sweep
    in pure Python.
    """
    t, y = float(t0), [float(v) for v in y0]
    yield t, list(y)
    n = int(round((t1 - t0) / dt))
    for step in range(n):
        k1 = f(t, y)
        k2 = f(t + dt / 2, [y[i] + dt / 2 * k1[i] for i in range(len(y))])
        k3 = f(t + dt / 2, [y[i] + dt / 2 * k2[i] for i in range(len(y))])
        k4 = f(t + dt, [y[i] + dt * k3[i] for i in range(len(y))])
        y = [y[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(len(y))]
        # Recomputing t from the step index rather than accumulating t += dt: accumulating
        # drifts by ~n*eps over a long run, and the drift is systematic, not noise.
        t = t0 + (step + 1) * dt
        yield t, list(y)


def threshold_crossings(samples, index: int = 0, threshold: float = 0.0,
                        rising: bool = True, refractory: float = 0.0) -> list[float]:
    """Times at which component `index` crosses `threshold`, linearly interpolated.

    `refractory` discards a crossing within that interval of the previous one, which is how a
    single noisy excursion across the threshold is kept from counting twice. It is a property
    of the detector, not of the system, so the caller must choose it knowing the system -- the
    default of 0.0 does no suppression and will double-count a wobbling crossing.
    """
    out: list[float] = []
    prev_t = prev_v = None
    for t, y in samples:
        v = y[index]
        if prev_v is not None:
            crossed = (prev_v < threshold <= v) if rising else (prev_v > threshold >= v)
            if crossed:
                # Linear interpolation for the crossing time. prev_v != v is guaranteed by the
                # strict inequality on one side of `crossed`.
                frac = (threshold - prev_v) / (v - prev_v)
                t_cross = prev_t + frac * (t - prev_t)
                if not out or (t_cross - out[-1]) >= refractory:
                    out.append(t_cross)
        prev_t, prev_v = t, v
    return out


def max_step_for(f, y0, t0, t1, dt, index: int = 0, bound: float = 1e4) -> bool:
    """Did the trajectory stay finite and bounded? A cheap guard against a step that is too big.

    Not a convergence test: it catches blow-up, not quiet inaccuracy. A caller comparing runs
    should also halve dt once and check the metric it cares about barely moves, which is the
    only check that speaks to the quantity actually being reported.
    """
    for _, y in rk4(f, y0, t0, t1, dt):
        v = y[index]
        if v != v or abs(v) > bound:   # NaN or blow-up
            return False
    return True
