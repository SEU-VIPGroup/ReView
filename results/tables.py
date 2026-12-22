"""Recompute the simulation tables of the paper from the per-cell success counts.

    python results/tables.py          # Table 1, Table 2 and feature choice, as text
    python results/tables.py --check  # compare every entry with the published values

``cells.csv`` has one row per simulator, policy, method, task, drift level and camera draw.
Needs only the Python standard library.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
TASKS = [("robomimic", "square"), ("robomimic", "lift"), ("robomimic", "can"),
         ("maniskill", "pull"), ("maniskill", "push"), ("maniskill", "roll_ball")]
POLICIES = ("DP", "ACT", "SmolVLA", "pi0.5")
PUBLISHED = {  # success in percent: six tasks, then their average
    ("DP", "nominal"): (71.0, 99.0, 89.0, 100.0, 91.0, 66.0, 86.0),
    ("DP", "no_adapt"): (14.2, 45.6, 35.0, 57.9, 29.1, 23.3, 34.2),
    ("DP", "oracle"): (24.4, 70.2, 66.4, 74.5, 30.0, 39.3, 50.8),
    ("DP", "actmad"): (14.4, 46.8, 35.2, 58.4, 28.9, 24.4, 34.7),
    ("DP", "review"): (26.2, 76.0, 76.4, 91.7, 54.9, 48.6, 62.3),
    ("ACT", "nominal"): (53.0, 100.0, 96.0, 99.0, 97.0, 62.0, 84.5),
    ("ACT", "no_adapt"): (31.2, 75.2, 65.0, 63.8, 43.9, 26.5, 50.9),
    ("ACT", "oracle"): (42.4, 98.6, 92.6, 73.1, 42.7, 40.0, 64.9),
    ("ACT", "actmad"): (29.4, 51.6, 46.8, 47.0, 44.2, 27.3, 41.1),
    ("ACT", "review"): (44.2, 99.6, 98.2, 80.3, 72.8, 43.4, 73.1),
    ("SmolVLA", "nominal"): (42.0, 95.0, 76.0, 95.0, 74.0, 43.0, 70.8),
    ("SmolVLA", "no_adapt"): (5.4, 44.8, 4.4, 39.2, 18.8, 8.4, 20.2),
    ("SmolVLA", "oracle"): (11.6, 92.6, 52.6, 82.8, 46.1, 11.4, 49.5),
    ("SmolVLA", "actmad"): (5.0, 45.8, 5.4, 49.8, 25.3, 7.5, 23.1),
    ("SmolVLA", "review"): (12.8, 88.6, 53.2, 64.6, 31.7, 15.8, 44.4),
    ("pi0.5", "nominal"): (76.0, 84.0, 80.0, 90.0, 56.0, 34.0, 70.0),
    ("pi0.5", "no_adapt"): (28.6, 47.4, 54.2, 65.8, 37.6, 37.8, 45.2),
    ("pi0.5", "oracle"): (46.2, 90.4, 71.6, 73.4, 36.4, 28.8, 57.8),
    ("pi0.5", "review"): (44.2, 90.2, 69.2, 81.9, 53.9, 29.9, 61.6),
}
SIGNALS = {  # DP, averaged over the three tasks of each simulator
    "no_adapt": (31.6, 36.8), "pooled": (32.5, 35.3), "rgb": (57.6, 61.8),
    "review-pix": (58.7, 57.3), "ecc": (58.5, 56.6), "review": (59.5, 65.1)}
FEATURES = {  # ManiSkill: pixels, the policy's own features, ImageNet layer 1
    "DP": (57.3, 65.1, 61.5), "ACT": (57.5, 65.5, 62.3),
    "SmolVLA": (43.3, 37.4, 47.3), "pi0.5": (48.8, 55.2, 56.8)}


def read(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    counts = defaultdict(lambda: [0, 0])
    cameras = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in read("cells.csv"):
        key = (row["policy"], row["method"], row["simulator"], row["task"])
        for total in (counts[key], cameras[key][row["camera"]]):
            total[0] += int(row["successes"])
            total[1] += int(row["trials"])
    for row in read("nominal.csv"):
        counts[row["policy"], "nominal", row["simulator"], row["task"]] = [
            int(row["successes"]), int(row["trials"])]

    def rate(policy, method, task):
        successes, trials = counts[(policy, method, *task)]
        return 100 * successes / trials

    def simulator_average(policy, method, simulator):
        return mean(rate(policy, method, task) for task in TASKS if task[0] == simulator)

    errors = []

    def compare(label, value, published):
        if abs(value - published) > 0.0501:
            errors.append(f"{label}: recomputed {value:.2f}, published {published}")

    print("Table 1: task success (%), subscript SD over five cameras")
    print(f"{'':22}" + "".join(f"{task:>14}" for _, task in TASKS) + f"{'average':>10}")
    for policy in POLICIES:
        for method in ("nominal", "no_adapt", "oracle", "actmad", "review"):
            if (policy, method) not in PUBLISHED:
                continue
            values, cells = [rate(policy, method, task) for task in TASKS], []
            for task, value in zip(TASKS, values):
                groups = [100 * a / b for a, b in cameras[(policy, method, *task)].values()]
                cells.append(f"{value:7.1f}" + (f" ±{stdev(groups):4.1f} " if len(groups) > 1 else " " * 7))
            print(f"{policy:>8} {method:<13}" + "".join(cells) + f"{mean(values):10.1f}")
            for label, value, published in zip([*(t for _, t in TASKS), "average"],
                                               [*values, mean(values)], PUBLISHED[policy, method]):
                compare(f"{policy} {method} {label}", value, published)
    print("\nTable 2 (left): DP success (%) by matching signal")
    for method, published in SIGNALS.items():
        values = [simulator_average("DP", method, s) for s in ("robomimic", "maniskill")]
        print(f"{method:<14}" + "".join(f"{v:8.1f}" for v in values))
        for simulator, value, expected in zip(("robomimic", "maniskill"), values, published):
            compare(f"signal {method} {simulator}", value, expected)
    print("\nTable 2 (right): ManiSkill success (%) with pixels, own and ImageNet features")
    for policy, published in FEATURES.items():
        values = [simulator_average(policy, m, "maniskill") for m in ("review-pix", "review", "review-imagenet")]
        print(f"{policy:<14}" + "".join(f"{v:8.1f}" for v in values))
        for method, value, expected in zip(("pixels", "own", "imagenet"), values, published):
            compare(f"features {policy} {method}", value, expected)
    if args.check:
        print("\n" + ("\n".join(errors) if errors else "All entries match the published values."))
        raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
