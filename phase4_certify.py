"""Apply the mirror-first certificate to an external two-material prediction."""

import argparse
from fractions import Fraction as F
from math import sqrt

from phase4_mirror_solver import certify_prediction
from select_modes_2d import read_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON with kappa, load and prediction coefficients")
    parser.add_argument("--tolerance", type=F, default=F(3, 200))
    args = parser.parse_args()
    problem, trial, _ = read_candidate(args.input)
    result = certify_prediction(problem, trial, args.tolerance)
    lower, upper = result["lower_sq"], result["upper_sq"]
    print(f"status={result['status']} route={result['route']} tolerance={args.tolerance}")
    print(f"lower_sq={lower}\nupper_sq={upper}")
    print(f"energy error (rounded): [{sqrt(lower):.9g}, {sqrt(upper):.9g}]")


if __name__ == "__main__":
    main()
