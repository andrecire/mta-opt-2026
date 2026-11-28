"""Optimize the fictional MTA portfolio case using SciPy and HiGHS.

Keep portfolio-case.csv in the same folder. Install SciPy if needed:
    python -m pip install scipy
    python portfolio-starter.py --max-loss 8
Change --max-loss to compare different loss limits in percentage points.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


FUND = 50_000
TECH_CAP = 0.30
LIQUID_MINIMUM = 0.20


def read_case(path):
    assets = {}
    probabilities = {}
    returns = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            asset, scenario = row["asset"], row["scenario"]
            flags = (int(row["tech_sector"]), int(row["liquid"]))
            probability = float(row["probability_pct"]) / 100
            rate = float(row["return_pct"]) / 100
            if any(flag not in (0, 1) for flag in flags):
                raise ValueError(f"Use 0 or 1 for the asset flags on {asset}.")
            if not 0 <= probability <= 1 or not np.isfinite(rate):
                raise ValueError(f"Invalid probability or return for {asset} / {scenario}.")
            if assets.setdefault(asset, flags) != flags:
                raise ValueError(f"Asset flags disagree for {asset}.")
            if probabilities.setdefault(scenario, probability) != probability:
                raise ValueError(f"Probabilities disagree for {scenario}.")
            if (scenario, asset) in returns:
                raise ValueError(f"Duplicate row for {asset} / {scenario}.")
            returns[scenario, asset] = rate

    if not assets or not np.isclose(sum(probabilities.values()), 1):
        raise ValueError("List assets and use scenario probabilities that sum to 100%.")
    if len(returns) != len(assets) * len(probabilities):
        raise ValueError("Provide one return for every asset in every scenario.")
    return assets, probabilities, returns


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-loss", type=float, default=8, help="loss cap in percent")
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("portfolio-case.csv"))
    args = parser.parse_args()
    if not 0 <= args.max_loss <= 100:
        parser.error("--max-loss must be between 0 and 100")
    try:
        assets, probabilities, returns = read_case(args.csv)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    # Rows are scenarios and columns are assets. Rates are fractions, e.g. 8% = 0.08.
    R = np.array([[returns[scenario, asset] for asset in assets] for scenario in probabilities])
    p = np.array(list(probabilities.values()))
    tech, liquid = np.array(list(assets.values())).T
    expected = p @ R
    loss_cap = args.max_loss / 100

    # linprog minimizes c @ w. The negative sign makes it maximize expected return.
    result = linprog(
        c=-expected,
        A_ub=np.vstack([tech, -liquid, -R]),
        b_ub=[TECH_CAP, -LIQUID_MINIMUM, *([loss_cap] * len(probabilities))],
        A_eq=[np.ones(len(assets))],
        b_eq=[1],
        bounds=(0, 1),
        method="highs",
    )
    if not result.success:
        print(result.message)
        return 1

    w = result.x
    print(f"Optimal allocation for a {args.max_loss:g}% modeled loss cap")
    for asset, weight in zip(assets, w):
        print(f"  {asset:<23} {weight:>7.2%}  ${FUND * weight:>9,.2f}")
    print(f"\nExpected return: {expected @ w:+.2%}")
    print(f"Tech allocation: {tech @ w:.2%} (cap {TECH_CAP:.0%})")
    print(f"Liquid allocation: {liquid @ w:.2%} (minimum {LIQUID_MINIMUM:.0%})")
    print("\nStress test")
    for scenario, rate in zip(probabilities, R @ w):
        print(f"  {scenario:<23} {rate:>+7.2%}  {FUND * rate:>+10,.2f} CAD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
