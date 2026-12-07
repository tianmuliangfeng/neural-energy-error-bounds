"""A rational parameter surrogate fitted to three conforming Ritz training labels.

The labels use only the load and the two-patch finite element system. For a
fixed load, the fitted coefficients are in span{1, 1/kappa, 1/(1+kappa)}.

On this mirror-symmetric pair of equal-order patches, static condensation of
the two interior blocks gives the same unit-coefficient trace Schur matrix S
on each side. The trace equation is (1+kappa) S t = b, with b independent
of kappa. The left interior solution depends affinely on t; the right one is
a sum of a 1/kappa load term and a trace term. Hence all Ritz coefficients
lie in the three-feature space. The surrogate reproduces this discrete Ritz
field in exact arithmetic; it still has discretization error against the PDE.
"""

from dataclasses import dataclass

from modal_core import F, Problem, Projection, trial_basis


TRAINING_KAPPAS = (F(1, 2), F(2), F(4))


def ritz_label(kappa, loads, modes):
    problem = Problem(kappa, loads)
    projection = Projection(problem.inner, problem.load)
    for mode in modes:
        projection.add(mode)
    return projection.coefficients()


def _fit_weights(kappas):
    # p(k) = k(1+k)c(k) is quadratic. Its Lagrange interpolation from the three
    # labels recovers p0+p1*k+p2*k², giving c(k)=A+B/k+C/(1+k) with
    # A=p2, B=p0, C=p1-p0-p2.
    weights = []
    for k in kappas:
        other_a, other_b = (x for x in kappas if x != k)
        scale = k * (1 + k) / ((k - other_a) * (k - other_b))
        p0, p1, p2 = scale * other_a * other_b, -scale * (other_a + other_b), scale
        weights.append((p2, p0, p1 - p0 - p2))
    return weights


@dataclass
class Model:
    degree: int
    coefficients: dict
    training_kappas: tuple

    @property
    def dofs(self):
        return len(self.coefficients)

    def predict(self, kappa):
        k = F(kappa)
        if k <= 0:
            raise ValueError("kappa must be positive")
        one_over_k, one_over_sum = 1/k, 1/(1+k)
        return {mode: a + b*one_over_k + c*one_over_sum
                for mode, (a, b, c) in self.coefficients.items()}


def train(loads, degree=5):
    """Solve three same-degree Ritz systems and fit the three parameter features."""
    modes = trial_basis(degree)
    loads = tuple(loads)
    labels = [ritz_label(k, loads, modes) for k in TRAINING_KAPPAS]
    weights = _fit_weights(TRAINING_KAPPAS)
    fitted = {}
    for mode in modes:
        fitted[mode] = tuple(sum((weights[i][j] * label[mode] for i, label in enumerate(labels)), F(0))
                             for j in range(3))
    return Model(degree, fitted, TRAINING_KAPPAS)
