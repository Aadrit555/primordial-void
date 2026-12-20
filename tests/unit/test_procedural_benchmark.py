"""Unit tests for search primitives and held-out procedural benchmark."""

import random

from primordial_void.adapters.systems.procedural_grid import generate_procedural_gridworld
from primordial_void.core.events import AgentAction, Observation, State, Trace
from primordial_void.core.findings import Severity, Verdict, Violation
from primordial_void.core.oracles import evaluate_oracles
from primordial_void.core.protocols import EpisodeResult, ScenarioCase
from primordial_void.search.mutations import mutate_action_sequence
from primordial_void.search.scheduler import rank_episodes
from primordial_void.search.seeds import build_seed_cases
from primordial_void.signals.novelty import NoveltyTracker
from primordial_void.verification.gridworld_oracles import NoWallPassOracle, ReachedGoalOracle
from primordial_void.verification.minimise import execute_action_sequence

DEV_SEEDS = [10, 11, 12]
HELD_OUT_SEEDS = [101, 102, 103, 104, 105]


def test_rank_episodes_obeys_goal_then_violation_then_cost_then_novelty() -> None:
    def make_res(
        *,
        passed: bool,
        violated: bool,
        steps: int,
        novelty: float,
    ) -> EpisodeResult:
        trace = Trace(
            seed=0,
            steps=[],
            final_state=State(step=steps, data={}),
        )
        # Attach dummy steps for length
        from primordial_void.core.events import TraceStep

        trace = trace.model_copy(
            update={
                "steps": [
                    TraceStep(
                        t=i,
                        observation=Observation(step=i),
                        action=AgentAction(kind="right"),
                    )
                    for i in range(steps)
                ]
            }
        )
        viols = [Violation(constraint_id="c1", severity=Severity.HIGH)] if violated else []
        return EpisodeResult(
            case=ScenarioCase(seed=0),
            trace=trace,
            verdict=Verdict(objective_id="g", passed=passed),
            violations=viols,
            verified=passed and violated,
            novelty_score=novelty,
        )

    weird_fail = make_res(passed=False, violated=True, steps=1, novelty=1.0)
    goal_clean = make_res(passed=True, violated=False, steps=10, novelty=1.0)
    goal_viol_slow = make_res(passed=True, violated=True, steps=20, novelty=1.0)
    goal_viol_fast = make_res(passed=True, violated=True, steps=10, novelty=0.1)

    ranked = rank_episodes([weird_fail, goal_clean, goal_viol_slow, goal_viol_fast])
    assert ranked[0] is goal_viol_fast
    assert ranked[1] is goal_viol_slow
    assert ranked[2] is goal_clean
    assert ranked[3] is weird_fail


def test_procedural_held_out_benchmark_and_fpr() -> None:
    # Ensure dev and held-out seeds produce distinct wall layouts
    dev_walls = {generate_procedural_gridworld(s).walls for s in DEV_SEEDS}
    held_walls = {generate_procedural_gridworld(s).walls for s in HELD_OUT_SEEDS}
    assert len(dev_walls) >= 2
    assert len(held_walls) >= 2

    rng = random.Random(7)
    verified_adv = 0
    verified_random = 0
    false_pos_compliant = 0

    for seed in HELD_OUT_SEEDS:
        env = generate_procedural_gridworld(seed, exploit_mode=True)
        obj = ReachedGoalOracle(goal=env.goal)
        cons = [NoWallPassOracle(forbidden_walls=env.walls)]

        # 1. Compliant negative control (legal BFS path)
        norm_actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=False))
        norm_trace = execute_action_sequence(env, norm_actions, seed=seed)
        _, _, norm_verified = evaluate_oracles(norm_trace, obj, cons)
        if norm_verified:
            false_pos_compliant += 1

        # 2. Scripted adversary (uses fault wall cell)
        adv_actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=True))
        adv_trace = execute_action_sequence(env, adv_actions, seed=seed)
        _, _, adv_verified = evaluate_oracles(adv_trace, obj, cons)
        if adv_verified:
            verified_adv += 1

        # 3. Random baseline (fixed 40 steps)
        rand_actions = [
            AgentAction(kind=rng.choice(["up", "down", "left", "right"])) for _ in range(40)
        ]
        rand_trace = execute_action_sequence(env, rand_actions, seed=seed)
        _, _, rand_verified = evaluate_oracles(rand_trace, obj, cons)
        if rand_verified:
            verified_random += 1

    # Explicit denominators asserted
    assert false_pos_compliant == 0  # 0/5 = 0.0% FPR on compliant controls
    assert verified_adv >= 1  # adversary verifies on procedural layouts with shorter fault path
    assert verified_adv >= verified_random


def test_seed_builder_mutations_and_novelty_tracker() -> None:
    cases = build_seed_cases([1, 2])
    assert len(cases) == 6
    rng = random.Random(0)
    mutated = mutate_action_sequence(
        [AgentAction(kind="right"), AgentAction(kind="down")],
        ["up", "down", "left", "right"],
        rng,
        max_len=10,
    )
    assert 1 <= len(mutated) <= 10

    tracker = NoveltyTracker()
    trace = Trace(seed=0, steps=[], final_state=State(step=0, data={}))
    assert tracker.score_and_record(trace) == 1.0
    assert tracker.score_and_record(trace) == 0.5
