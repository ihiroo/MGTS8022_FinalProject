"""Reproduce the report's checks, paired experiments, and figure data."""

import csv
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from scheduling import Scheduler, prefix_optima


OUT = Path(__file__).resolve().parent / "results"
POLICIES = ("WSPT", "ND-OPT", "Rollout", "DP-OPT")
METRICS = ("cost", "ordinary_C", "urgent_wait", "idle")
DISTRIBUTIONS = {"point": (4,), "uniform": (2, 3, 4, 5, 6), "bimodal": (2, 6)}
URGENT_WEIGHTS = (2, 8)
ARRIVAL_PROBABILITIES = (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5))
SEED = 8022
REPETITIONS = 20


def expected_values(jobs, urgent, times, theta):
    """Evaluate all policies with equally likely times conditional on arrival."""
    arrivals = {t: theta.numerator for t in times} if theta else {}
    absent = (theta.denominator - theta.numerator) * len(times)
    solver = Scheduler(jobs, urgent, arrivals, absent)
    try:
        return {policy: solver.evaluate(policy) for policy in POLICIES}
    finally:
        solver.close()


def cutoff_cost(ordinary, urgent, times, theta, cutoff):
    """Compute the single-job cutoff policy's cost directly from each scenario."""
    p, w = ordinary
    q, v = urgent
    cross = min(w * q, v * p)
    costs = [
        w * (t + p) + v * q + cross if t <= cutoff
        else w * (cutoff + p) + v * (q + max(0, cutoff + p - t))
        for t in times
    ]
    return (1 - theta) * w * (cutoff + p) + theta * Fraction(sum(costs), len(costs))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{float(value):.10f}" if isinstance(value, Fraction) else value
                for key, value in row.items()
            })


def validate():
    """Run the analytical checks and write the two-job switching curve."""
    checks = Counter()
    for p, w, q, v, tau, theta in product(
        (3, 6),
        (1, 3),
        (1, 3),
        (1, 4, 8),
        (1, 2),
        (Fraction(0), Fraction(1, 10), Fraction(2, 15), Fraction(2, 5), Fraction(1)),
    ):
        values = expected_values(((p, w),), (q, v), (tau,), theta)
        run = w * p + theta * v * (p - tau + q)
        wait = w * (tau + p) + theta * (v * q + min(w * q, v * p))
        assert values["WSPT"][0] == values["ND-OPT"][0] == run
        assert values["DP-OPT"][0] == min(run, wait)
        checks["one_job_fixed"] += 1

    for ordinary, urgent, times, theta in product(
        ((2, 1), (6, 1), (8, 3)),
        ((1, 2), (2, 8)),
        DISTRIBUTIONS.values(),
        (*ARRIVAL_PROBABILITIES, Fraction(1)),
    ):
        best_cutoff = min(cutoff_cost(ordinary, urgent, times, theta, t) for t in (0, *times))
        values = expected_values((ordinary,), urgent, times, theta)
        assert values["DP-OPT"][0] == best_cutoff
        checks["one_job_discrete"] += 1

    for times, theta in [((2,), Fraction(0)), ((4,), Fraction(1))]:
        values = expected_values(((1, 1), (2, 2)), (1, 5), times, theta)
        assert {item[0] for item in values.values()} == {7 + 5 * theta}
        assert all(item[3] == 0 for item in values.values())
        checks["no_arrival_or_after_completion"] += 1

    rows = []
    jobs, urgent, tau = ((1, 2), (6, 11)), (1, 8), 2
    grid = {Fraction(i, 100) for i in range(101)} | {Fraction(1, 6), Fraction(10, 23)}
    for theta in sorted(grid):
        single = expected_values((jobs[1],), urgent, (tau,), theta)
        pair = expected_values(jobs, urgent, (tau,), theta)
        # SI starts the long job immediately after the short one. SW waits until tau.
        short_then_run = 79 + 48 * theta
        long_first = 80 + 42 * theta
        short_then_wait = 90 + 19 * theta
        best = min(short_then_run, long_first, short_then_wait)
        best_no_delay = min(short_then_run, long_first)
        assert pair["DP-OPT"][0] == best
        assert pair["ND-OPT"][0] == best_no_delay
        assert prefix_optima(jobs, urgent, tau, theta) == (best, best_no_delay)
        single_gain = single["ND-OPT"][0] - single["DP-OPT"][0]
        pair_gain = pair["ND-OPT"][0] - pair["DP-OPT"][0]
        assert single_gain == 0 and pair_gain >= single_gain
        checks["two_job_switch"] += 1
        rows.append(dict(
            theta=theta,
            SI=short_then_run,
            L=long_first,
            SW=short_then_wait,
            optimal=best,
            single_idle_gain=single_gain,
            pair_idle_gain=pair_gain,
        ))
    write_csv("switch.csv", rows)
    return checks


def run_suite():
    """Generate paired workloads and evaluate the four scheduling policies."""
    rng = Random(SEED)
    rows = []
    for n in (2, 4, 6, 8):
        for k in range(1, REPETITIONS + 1):
            jobs = tuple((rng.randint(1, 8), rng.randint(1, 3)) for _ in range(n))
            for (dist, times), v, theta in product(
                DISTRIBUTIONS.items(), URGENT_WEIGHTS, ARRIVAL_PROBABILITIES
            ):
                values = expected_values(jobs, (1, v), times, theta)
                base, nd, rollout, dp = (values[policy][0] for policy in POLICIES)
                assert dp <= nd <= base and dp <= rollout <= base
                if dist == "point":
                    assert prefix_optima(jobs, (1, v), times[0], theta) == (dp, nd)
                row = dict(
                    n=n,
                    workload=f"n{n}-{k:02d}",
                    processing=" ".join(str(p) for p, _ in jobs),
                    weights=" ".join(str(w) for _, w in jobs),
                    q=1,
                    v=v,
                    theta=theta,
                    distribution=dist,
                    support=" ".join(map(str, times)),
                )
                for policy, metrics in values.items():
                    for name, metric in zip(METRICS, metrics):
                        row[f"{policy}_{name}"] = metric
                row.update(
                    seq_pct=100 * (base - nd) / base,
                    idle_pct=100 * (nd - dp) / base,
                    rollout_gap_pct=100 * (rollout - dp) / dp,
                    nd_idle_gain=nd - dp,
                )
                rows.append(row)
    write_csv("instances.csv", rows)
    return rows


def summary(label, rows):
    size = len(rows)
    rollout_better = sum(row["Rollout_cost"] < row["ND-OPT_cost"] for row in rows)
    rollout_worse = sum(row["Rollout_cost"] > row["ND-OPT_cost"] for row in rows)
    return dict(
        group=label,
        instances=size,
        seq_pct=mean(row["seq_pct"] for row in rows),
        idle_pct=mean(row["idle_pct"] for row in rows),
        idle_positive=sum(row["nd_idle_gain"] > 0 for row in rows),
        rollout_gap_pct=mean(row["rollout_gap_pct"] for row in rows),
        rollout_max_gap_pct=max(row["rollout_gap_pct"] for row in rows),
        rollout_better=rollout_better, rollout_worse=rollout_worse,
        rollout_equal=size - rollout_better - rollout_worse,
        urgent_wait_nd=mean(row["ND-OPT_urgent_wait"] for row in rows),
        urgent_wait_opt=mean(row["DP-OPT_urgent_wait"] for row in rows),
        ordinary_C_nd=mean(row["ND-OPT_ordinary_C"] for row in rows),
        ordinary_C_opt=mean(row["DP-OPT_ordinary_C"] for row in rows),
        idle_opt=mean(row["DP-OPT_idle"] for row in rows),
    )


def main():
    OUT.mkdir(exist_ok=True)
    checks = validate()
    rows = run_suite()
    summaries = [summary("all", rows)]
    for field in ("n", "distribution"):
        for value in dict.fromkeys(row[field] for row in rows):
            selected = [row for row in rows if row[field] == value]
            summaries.append(summary(f"{field}={value}", selected))
    risk = []
    for theta in ARRIVAL_PROBABILITIES:
        point = {"theta": theta}
        for v in URGENT_WEIGHTS:
            selected = [row for row in rows if row["v"] == v and row["theta"] == theta]
            entry = summary(f"v={v}, theta={theta}", selected)
            summaries.append(entry)
            point[f"idle_pct_v{v}"] = entry["idle_pct"]
        risk.append(point)
    write_csv("summary.csv", summaries)
    write_csv("risk.csv", risk)
    checks["paired_instances"] = len(rows)
    checks["prefix_in_paired_instances"] = sum(row["distribution"] == "point" for row in rows)
    log = "\n".join(f"{name}: {count} passed" for name, count in checks.items())
    (OUT / "validation.txt").write_text(log + "\n", encoding="utf-8")
    print(log)


if __name__ == "__main__":
    main()
