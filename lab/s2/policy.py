"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    # Work in the system, in tasks. Workers that are still starting are counted in `current`
    # exactly once (ready + starting), so we never double-order them.
    backlog = obs.waiting + obs.running
    # Arrival rate from how the backlog moved since the last decision:
    # arrivals = change in backlog + what the ready workers cleared in between.
    last = mem.get("last")
    rate, slope = mem.get("rate", 0.0), mem.get("slope", 0.0)
    if last is not None:
        dt = max(1e-6, obs.t - last[0])
        served = min(last[1] + rate * dt, obs.ready * obs.capacity * dt)
        inst = max(0.0, (backlog - last[1] + served) / dt)
        new_rate = ALPHA * inst + (1 - ALPHA) * rate if rate else inst
        slope = BETA * (new_rate - rate) / dt + (1 - BETA) * slope
        rate = new_rate
    mem["last"], mem["rate"], mem["slope"] = (obs.t, backlog), rate, slope

    # Plan for the rate expected when a worker ordered NOW becomes ready (one cold start away),
    # and drain the current backlog within HORIZON seconds.
    ahead = max(0.0, rate + max(0.0, slope) * min(obs.cold_s, LOOKAHEAD_CAP))
    need_rate = math.ceil(ahead / obs.capacity * HEADROOM)
    need_backlog = math.ceil(backlog / (obs.capacity * HORIZON))
    desired = max(need_rate, need_backlog, MIN_WORKERS)

    current = obs.ready + obs.starting
    if desired >= current:
        mem["low_since"] = None
        return desired
    # Scale down only after the lower need has persisted for HOLD seconds (a dip shorter than
    # T_cold would cost a fresh cold start when load returns), and gradually.
    since = mem.get("low_since")
    if since is None:
        mem["low_since"] = obs.t
        return current
    if obs.t - since < max(HOLD_MIN, HOLD_COLD * obs.cold_s):
        return current
    return max(desired, math.ceil(current * SHRINK))


ALPHA, BETA, LOOKAHEAD_CAP, HEADROOM = 0.5, 0.8, 40.0, 1.1
HORIZON, HOLD_MIN, HOLD_COLD, SHRINK = 1.0, 15.0, 1.0, 0.75


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
