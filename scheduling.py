"""Exact scheduling policies and independent checks for the report."""

from fractions import Fraction
from functools import cache


class Scheduler:
    """Solve one instance with integer-time, nonpreemptive jobs.

    Each job is a (processing time, weight) pair. The ``arrivals`` map stores
    integer probability masses by arrival time, and ``absent`` stores the mass
    of no urgent arrival. Dividing by their sum gives the probabilities.

    A state (t, s, z) records the current time, a bit mask of unfinished
    ordinary jobs, and the urgent job status. Status 0 means no arrival has
    been observed, 1 means the urgent job is ready, and 2 means it is finished.
    """

    def __init__(self, jobs, urgent, arrivals, absent):
        self.n = len(jobs)
        self.full = (1 << self.n) - 1
        self.urgent = self.n
        self.wait = self.n + 1
        all_jobs = (*jobs, urgent)
        self.p, self.w = zip(*all_jobs)
        self.arrivals = dict(sorted(arrivals.items()))
        self.absent = absent
        self.total = absent + sum(arrivals.values())
        self.horizon = max(arrivals, default=0)
        self.past_mass = [0]
        self.past_moment = [0]
        for t in range(1, self.horizon + 1):
            mass = arrivals.get(t, 0)
            self.past_mass.append(self.past_mass[-1] + mass)
            self.past_moment.append(self.past_moment[-1] + t * mass)
        self.priority = sorted(
            range(self.n + 1), key=lambda j: (-Fraction(self.w[j], self.p[j]), j)
        )
        self.weights = [0] * (self.full + 1)
        for s in range(1, self.full + 1):
            bit = s & -s
            self.weights[s] = self.weights[s ^ bit] + self.w[bit.bit_length() - 1]
        # Per-instance caches can be discarded after each experiment.
        self.choose = cache(self.choose)
        self.value = cache(self.value)
        self.suffix = cache(self.suffix)

    def close(self):
        """Clear the memoized states for this instance."""
        self.choose.cache_clear()
        self.value.cache_clear()
        self.suffix.cache_clear()

    def released(self, s, z):
        available = s | ((1 << self.urgent) if z == 1 else 0)
        return [j for j in self.priority if available & (1 << j)]

    def suffix(self, s, z):
        t = cost = 0
        for j in self.released(s, z):
            t += self.p[j]
            cost += self.w[j] * t
        return cost

    def choose(self, policy, t, s, z):
        jobs = self.released(s, z)
        if policy == "WSPT" or z != 0 or t >= self.horizon:
            return jobs[0]
        # Rollout uses WSPT to score actions and chooses again at the next state.
        continuation = "WSPT" if policy == "Rollout" else policy
        actions = jobs if policy == "ND-OPT" else jobs + [self.wait]
        # Job priorities break cost ties; a processing action precedes waiting.
        return min(
            actions, key=lambda action: self.action_cost(continuation, t, s, action)
        )

    def value(self, policy, t, s, z):
        # For z=0, store the cost scaled by the mass of no arrival by t.
        # For z=1 or z=2, the remaining cost is deterministic and unscaled.
        if z != 0:
            return self.suffix(s, z)
        cutoff = min(t, self.horizon)
        remaining = self.total - self.past_mass[cutoff]
        if remaining == 0:
            return 0
        if t >= self.horizon:
            return remaining * self.suffix(s, 0)
        if s == 0:
            return (remaining - self.absent) * self.w[self.urgent] * self.p[self.urgent]
        action = self.choose(policy, t, s, z)
        return self.action_cost(policy, t, s, action)

    def action_cost(self, continuation, t, s, action):
        # Includes arrivals at the action end, which are observed at the next decision.
        duration, rest = (
            (1, s) if action == self.wait else (self.p[action], s ^ (1 << action))
        )
        end = t + duration
        cutoff = min(end, self.horizon)
        arrivals = self.past_mass[cutoff] - self.past_mass[t]
        first_moment = self.past_moment[cutoff] - self.past_moment[t]
        remaining = self.total - self.past_mass[t]
        return (
            duration * self.weights[s] * remaining
            + self.w[self.urgent] * (end * arrivals - first_moment)
            + arrivals * self.suffix(rest, 1)
            + self.value(continuation, end, rest, 0)
        )

    def scenario(self, policy, arrival):
        """Replay a deterministic policy and score it directly from completion times."""
        t, s, z, idle = 0, self.full, 0, 0
        ordinary_cost = ordinary_completion = urgent_delay = 0
        while s or z == 1:
            action = self.choose(policy, t, s, z)
            if action == self.wait:
                idle += 1
                t += 1
            else:
                t += self.p[action]
                if action == self.urgent:
                    urgent_delay = t - self.p[action] - arrival
                    z = 2
                else:
                    s ^= 1 << action
                    ordinary_cost += self.w[action] * t
                    ordinary_completion += t
            if z == 0 and arrival is not None and arrival <= t:
                z = 1
        urgent_cost = 0 if arrival is None else self.w[self.urgent] * (
            self.p[self.urgent] + urgent_delay
        )
        return ordinary_cost + urgent_cost, ordinary_completion, urgent_delay, idle

    def evaluate(self, policy):
        """Return expected cost, mean ordinary completion, urgent wait, and idle."""
        totals = [0, 0, 0, 0]
        scenarios = [(None, self.absent), *self.arrivals.items()]
        for arrival, mass in scenarios:
            if mass:
                for i, metric in enumerate(self.scenario(policy, arrival)):
                    totals[i] += mass * metric
        assert totals[0] == self.value(policy, 0, self.full, 0), (policy, totals)
        return (
            Fraction(totals[0], self.total),
            Fraction(totals[1], self.total * self.n),
            Fraction(totals[2], self.total - self.absent) if self.arrivals else None,
            Fraction(totals[3], self.total),
        )


def prefix_optima(jobs, urgent, tau, theta):
    """Return the unrestricted and non-delay optima for a fixed arrival time."""
    q, v = urgent
    n = len(jobs)
    full = (1 << n) - 1
    length, weight, cost, cross = ([0] * (full + 1) for _ in range(4))
    for s in range(1, full + 1):
        members = [jobs[i] for i in range(n) if s & (1 << i)]
        length[s] = sum(p for p, _ in members)
        weight[s] = sum(w for _, w in members)
        cross[s] = sum(min(w * q, v * p) for p, w in members)
        cost[s] = sum(w * p for p, w in members) + sum(
            min(w * pj, wj * p)
            for i, (p, w) in enumerate(members)
            for pj, wj in members[i + 1 :]
        )

    unrestricted, no_delay = [], []
    for s in range(full + 1):
        if length[s] > tau:
            continue
        rest = full ^ s
        wait_cost = (
            cost[s] + tau * weight[rest] + cost[rest] + theta * (v * q + cross[rest])
        )
        unrestricted.append(wait_cost)
        if length[s] == tau or not rest:
            no_delay.append(wait_cost)
        for j, (p, w) in enumerate(jobs):
            bit = 1 << j
            end = length[s] + p
            if rest & bit and length[s] < tau < end:
                suffix = rest ^ bit
                run_cost = (
                    cost[s]
                    + w * end
                    + end * weight[suffix]
                    + cost[suffix]
                    + theta * (v * (end - tau + q) + cross[suffix])
                )
                unrestricted.append(run_cost)
                no_delay.append(run_cost)
    return min(unrestricted), min(no_delay)
