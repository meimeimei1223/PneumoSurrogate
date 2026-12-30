"""Check Table 1 and the paired intervals from the current aggregate evaluation.
Use --legacy only for the earlier evaluation and figure.
"""
from pathlib import Path
import argparse
import csv
import hashlib

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("baseline", "full", "abdominal")
PRESSURES = (15, 12)
HEADER = [f"{m}_{p}" for p in PRESSURES for m in METHODS]


def read_inputs(directory):
    with (directory / "position_errors_mm.csv").open(encoding="utf-8-sig", newline="") as f:
        table = csv.reader(f)
        if next(table) != HEADER:
            raise ValueError("Unexpected table header")
        data = np.array(list(table), dtype=float)
    if data.shape != (194, 6) or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Expected 194 complete rows of nonnegative position errors")
    with np.load(directory / "bootstrap_counts.npz", allow_pickle=False) as saved:
        counts = saved["counts"]
        # Bind columns to the supplied numeric rows, independent of line endings.
        if hashlib.sha256(data.astype("<f8").tobytes()).hexdigest() != str(saved["rows_sha256"]):
            raise ValueError("The data or row order changed. Restore the distributed CSV.")
    if counts.dtype != np.uint8 or counts.shape != (2000, 194) or np.any(counts.sum(axis=1) != 194):
        raise ValueError("Invalid paired bootstrap counts")
    return data, counts


def estimates(data, counts):
    result = {}
    for i, pressure in enumerate(PRESSURES):
        block = data[:, 3*i:3*i+3]
        baseline, full, abdomen = block.T
        result[pressure] = {"means": block.mean(axis=0).tolist()}
        for key, paired in (("reduction", baseline - full), ("increase", abdomen - full)):
            # Each row records how often each individual was drawn in one resample.
            boot = (counts @ paired) / len(paired)
            lower, upper = np.quantile(boot, [0.025, 0.975], method="linear")
            result[pressure][key] = [float(paired.mean()), float(lower), float(upper)]
    return result


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    x, y = data[:, 1], data[:, 2]
    limit = int(np.ceil((max(x.max(), y.max()) + 0.5)/5)*5)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(5, 5))
        fig.subplots_adjust(left=.16, right=.96, bottom=.15, top=.95)
        ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
               xticks=range(0, limit+1, 5), yticks=range(0, limit+1, 5))
        ax.set_axisbelow(True)
        ax.grid(color="#dbe3e8", linewidth=.65)
        ax.plot([0, limit], [0, limit], ls="--", color="#45596c", lw=1.1)
        ax.scatter(x, y, s=23, color="#006775", alpha=.78, edgecolors="white", linewidths=.35)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Mean position error with full CT (mm)", labelpad=8)
        ax.set_ylabel("Mean position error with abdominal CT (mm)", labelpad=9)
        with output.open("xb") as f:
            fig.savefig(f, dpi=350, format="png")
        plt.close(fig)


def current():
    results = {}
    with np.load(HERE / "group_results.npz", allow_pickle=False) as z:
        if z["n"].tolist() != [194]:
            raise ValueError("Unexpected cohort size")
        for p in PRESSURES:
            totals = z[f"sums_{p}"]
            if totals.shape != (3,) or not np.isfinite(totals).all():
                raise ValueError("Expected three sums")
            baseline, full, abdominal = means = totals / 194
            results[p] = {"means": means.tolist()}
            for metric, value in (("reduction", baseline - full), ("increase", abdominal - full)):
                boot = z[f"{metric}_{p}"]
                if boot.shape != (2000,) or not np.isfinite(boot).all():
                    raise ValueError("Expected 2,000 bootstrap means")
                limits = np.quantile(boot, [0.025, 0.975], method="linear")
                results[p][metric] = [value, *limits]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="New PNG file for the 15 mmHg scatter plot")
    parser.add_argument("--legacy", action="store_true", help="2026-12-28 data only")
    options = parser.parse_args()
    if options.legacy:
        print("Legacy results for 2026-12-28")
        data, counts = read_inputs(HERE)
        stats = estimates(data, counts)
    else:
        if options.figure:
            parser.error("Current release contains aggregate data only. --figure requires --legacy.")
        print("Current results for 2026-12-30 (L5 boundary first)")
        stats = current()
    print("Mean anterior abdominal wall position error (mm)")
    print("Method                         15 mmHg    12 mmHg")
    for i, name in enumerate(("Mean displacement, full CT", "Regression, full CT", "Regression, abdominal CT")):
        print(f"{name:<29} {stats[15]['means'][i]:7.2f}    {stats[12]['means'][i]:7.2f}")
    for p in PRESSURES:
        print(f"\n{p} mmHg, paired differences in mm (95% bootstrap CI)")
        for key, label in (("reduction", "Baseline minus full CT"), ("increase", "Abdominal minus full CT")):
            d, lo, hi = stats[p][key]
            print(f"  {label:<25} {d:.2f} ({lo:.2f} to {hi:.2f})")
    if options.figure:
        plot(data, options.figure)
        print(f"\nSaved {options.figure}")


if __name__ == "__main__":
    main()
