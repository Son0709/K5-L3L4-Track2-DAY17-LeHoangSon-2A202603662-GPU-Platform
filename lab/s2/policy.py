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
    per_worker_tick = obs.capacity * DECIDE_EVERY          # tasks one worker clears per decision
    # Estimate the arrival rate from how the backlog moved since the last decision:
    # arrivals = change in backlog + what the ready workers could clear in between.
    last = mem.get("last")
    rate = mem.get("rate", 0.0)
    if last is not None:
        dt = max(1e-6, obs.t - last[0])
        served = min(last[1] + 0.0, obs.ready * obs.capacity * dt)
        inst = max(0.0, (backlog - last[1] + served) / dt)
        rate = 0.5 * rate + 0.5 * inst if rate else inst
    mem["last"], mem["rate"] = (obs.t, backlog), rate

    # Drain the backlog within one decision interval plus the steady load we see arriving.
    need_now = math.ceil(backlog / per_worker_tick)
    need_rate = math.ceil(rate / obs.capacity * 1.1)       # 10 % headroom for noise
    desired = max(need_now, need_rate, MIN_WORKERS)

    current = obs.ready + obs.starting
    if desired >= current:
        mem["low_since"] = None
        return desired
    # Scale down only after the lower need has persisted for ~ one cold start (a drop that
    # is shorter than T_cold would cost a fresh cold start when load comes back), and by
    # at most 25 % at a time.
    since = mem.get("low_since")
    if since is None:
        mem["low_since"] = obs.t
        return current
    if obs.t - since < max(15.0, obs.cold_s):
        return current
    return max(desired, math.ceil(current * 0.75))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
