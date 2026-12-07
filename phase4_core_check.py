"""Exact global-vs-folded checks on the explicitly listed 12 development cases."""

from direct_p_fem_2d import raise_order
from modal_core import F, Mode, Problem, Projection, bubble, primal_mode
from phase4_core import bounds, prepare, primal_energy_value
from select_modes_2d import load_family
from surrogate_2d import train


DEVELOPMENT_KAPPAS = (F(1, 10), F(1), F(10), F(100))
DEVELOPMENT_LOADS = ("constant", "linear_y", "split_y")


def check_global_pair(problem, fitted, models):
    # Add a degree-seven term outside the original trial space. Its residual
    # is tested directly below, independently of all folded calculations.
    direction = primal_mode("left", 2, 6)
    delta = F(1, 777)
    trial = {**fitted, direction: delta}
    rhs = problem.load(direction)
    residual = rhs - sum(c * problem.inner(b, direction) for b, c in fitted.items())
    assert residual - delta * problem.inner(direction, direction) != 0
    value = problem.primal_value(trial)
    assert value == primal_energy_value(problem, trial)
    assert value == (problem.primal_value(fitted) - 2*delta*residual
                     + delta**2 * problem.inner(direction, direction))

    primal = Projection(problem.inner, problem.load)
    flux = Projection(lambda b, c: problem.inner(b, c, True), problem.dual_rhs)
    for degree, model in models.items():
        raise_order(primal, flux, degree)
        row = bounds(problem, trial, model)
        assert row["status"] == "bounded" and row["primal_value"] == value
        assert row["compliance_lower_sq"] == primal.captured
        assert row["compliance_upper_sq"] == problem.tau_sq() - flux.captured
        assert row["lower_sq"] == max(F(0), value + primal.captured)
        assert row["upper_sq"] == problem.certificate_sq(trial, flux.coefficients())


def check_inputs():
    model = prepare(3)
    problem = Problem(1, load_family("constant"))
    invalid = (
        {Mode((1,), (1,), (1,)): F(1)},
        {Mode((0, 1), (0,), bubble(1)): F(1)},
    )
    for trial in invalid:
        try:
            bounds(problem, trial, model)
        except ValueError as exc:
            assert "continuous with zero exterior trace" in str(exc)
        else:
            raise AssertionError("Accepted a trial with inadmissible traces")

    # Unsupported input checks use the already-listed unit material. No
    # solution or accuracy benchmark is run for either negative input.
    for load in (Mode((0, 1), (1,), (1,)), Mode((1,), (1,), (0, 0, 1))):
        row = bounds(Problem(1, (load,)), {}, model)
        assert row["status"] == "unsupported" and "upper_sq" not in row
    try:
        prepare(1)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted a polynomial order outside the supported range")


def main():
    models = {p: prepare(p) for p in range(2, 6)}
    for name in DEVELOPMENT_LOADS:
        loads = load_family(name)
        learned = train(loads)
        for kappa in DEVELOPMENT_KAPPAS:
            check_global_pair(Problem(kappa, loads), learned.predict(kappa), models)
    check_inputs()
    print("Verified 48 global/half-domain pairs at Q2-Q5 on 12 development cases.")
    print("Verified 12 non-Ritz fields, invalid traces, loads and polynomial order.")


if __name__ == "__main__":
    main()
