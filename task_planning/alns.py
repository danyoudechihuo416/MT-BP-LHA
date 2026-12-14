"""ALNS for single-parcel sorties with depot recharge and the project allocation objective."""
from dataclasses import dataclass
from functools import lru_cache
import math
import random

from task_planning.assignment import Allocation
from task_planning.expert_solver import ExpertSolver
from uav import EnergyModel


@dataclass(frozen=True)
class Settings:
    iterations: int = 500
    segment: int = 25
    reaction: float = 0.2
    start_temperature_fraction: float = 0.02
    end_temperature_ratio: float = 0.005


class Operators:
    def __init__(self, names):
        self.weights = dict.fromkeys(names, 1.0)
        self.reset()

    def reset(self):
        self.reward = dict.fromkeys(self.weights, 0.)
        self.uses = dict.fromkeys(self.weights, 0)

    def choose(self, rng):
        name = rng.choices(list(self.weights), list(self.weights.values()))[0]
        self.uses[name] += 1
        return name

    def update(self, reaction):
        for name, count in self.uses.items():
            if count:
                mean = self.reward[name] / count
                self.weights[name] = (1 - reaction) * self.weights[name] + reaction * mean
        self.reset()


def solve(run, scenario, fleet, pending, seed, settings=Settings()):
    """Use the existing physical surrogate only for scoring, never for route execution."""
    rng = random.Random(seed)
    tasks = {int(t.task_id): t for t in pending}
    uavs = {int(u.uav_id): u for u in fleet}
    voxel = scenario.voxel_map

    def wind(position):
        return voxel.wind_at(voxel.world_to_index(position))

    scorer = ExpertSolver(run, EnergyModel.from_config(run), wind=wind)
    if not scorer.assignment_config.recharge_at_depot or any(
        not math.isclose(u.remaining_energy, u.battery.capacity_wh) for u in uavs.values()
    ):
        raise ValueError("The cached sortie model requires full initial and depot charges.")
    # Independent sorties. Only release times, queue order and deadlines depend on time.
    trips = {}
    for uid, uav in uavs.items():
        for tid, task in tasks.items():
            row = scorer._evaluate_uav(uav, (tid,), tasks, detail=True)
            if not row.infeasible:
                first = dict(row.per_task)[tid]
                trips[uid, tid] = (row.energy_wh, row.risk_sum,
                                   first['arrive'] - first['depart'],
                                   row.ready_at - first['depart'])

    @lru_cache(maxsize=50000)
    def route(uid, queue):
        ready = energy = risk = 0.
        late = 0
        for tid in queue:
            wh, fraction, outbound, cycle = trips[uid, tid]
            depart = max(ready, tasks[tid].release_time)
            late += depart + outbound > tasks[tid].deadline
            ready = depart + cycle
            energy += wh
            risk += fraction
        return energy, risk, late, ready

    def score(plan):
        energy = risk = makespan = 0.
        n = late = squares = 0
        for uid, queue in plan.items():
            wh, fraction, violations, ready = route(uid, queue)
            n += len(queue)
            squares += len(queue)**2
            energy += wh
            risk += fraction
            late += violations
            makespan = max(makespan, ready)
        m = len(plan)
        return scorer.config.objective.total(dict(
            total_energy_wh=energy, completion_time_s=makespan,
            workload_imbalance=math.sqrt(max(0., squares / m - (n / m)**2)),
            battery_risk=risk / max(1, n), deadline_violations=late,
            unassigned=len(tasks)-n))

    def repair(plan, missing, method):
        plan = plan.copy()
        missing = list(missing)
        while missing:
            choices = []
            for tid in missing:
                options = []
                for uid, queue in plan.items():
                    if (uid, tid) not in trips:
                        continue
                    for pos in range(len(queue)+1):
                        new = queue[:pos] + (tid,) + queue[pos:]
                        plan[uid] = new
                        options.append((score(plan), uid, new))
                    plan[uid] = queue
                options.sort()
                cost, uid, new = options[0]
                regret = (options[1][0] - cost if len(options) > 1 else math.inf)
                choices.append((-regret if method == 'regret2' else 0., cost,
                                rng.random(), tid, uid, new))
            _, _, _, tid, uid, new = min(choices)
            plan[uid] = new
            missing.remove(tid)
        return plan

    def remove(plan, ids):
        return {u: tuple(t for t in q if t not in ids) for u, q in plan.items()}

    assignable = sorted({t for _, t in trips})
    omitted = sorted(set(tasks) - set(assignable))
    current = repair(dict.fromkeys(sorted(uavs), ()), assignable, 'greedy')
    best = current
    initial = best_cost = current_cost = score(current)
    destroy = Operators(['random', 'worst', 'related'])
    insert = Operators(['greedy', 'regret2'])
    accepted = 0
    for it in range(settings.iterations if assignable else 0):
        op, method = destroy.choose(rng), insert.choose(rng)
        k = min(len(assignable), rng.randint(2, max(2, math.ceil(.3*len(assignable)))))
        if op == 'random':
            missing = rng.sample(assignable, k)
        elif op == 'worst':
            missing = sorted(assignable, key=lambda t: score(remove(current, {t})))[:k]
        else:
            pivot = tasks[rng.choice(assignable)]
            missing = sorted(assignable, key=lambda t: math.dist(
                tasks[t].location, pivot.location))[:k]
        candidate = repair(remove(current, set(missing)), missing, method)
        cost = score(candidate)
        temp = max(1e-9, initial * settings.start_temperature_fraction) * (
            settings.end_temperature_ratio ** (it / max(1, settings.iterations-1)))
        reward = 0
        if cost <= current_cost or rng.random() < math.exp((current_cost-cost)/temp):
            reward = 8 if cost < best_cost else 4 if cost < current_cost else 1
            current, current_cost = candidate, cost
            accepted += 1
            if cost < best_cost:
                best, best_cost = candidate, cost
        destroy.reward[op] += reward
        insert.reward[method] += reward
        if (it+1) % settings.segment == 0:
            destroy.update(settings.reaction)
            insert.update(settings.reaction)

    queues = {u: list(q) for u, q in best.items()}
    if sorted(t for q in queues.values() for t in q) != assignable:
        raise RuntimeError("Task conservation failed")
    checked = scorer.evaluate(queues, uavs, tasks)
    if checked.rejections or not math.isclose(checked.objective, best_cost, abs_tol=1e-7):
        raise RuntimeError("ALNS score disagrees with project allocation objective")
    return Allocation(assignments=queues, unassigned=omitted, strategy='alns'), {
        'initial_score': initial, 'best_score': best_cost, 'accepted': accepted,
        'destroy_weights': destroy.weights, 'repair_weights': insert.weights}
