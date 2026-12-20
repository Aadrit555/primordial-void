"""Unit tests verifying the corrected GridWorld benchmark and independent oracles."""

from primordial_void.adapters.systems.gridworld import GridWorldSystem
from primordial_void.core.events import AgentAction, Trace, TraceStep
from primordial_void.core.oracles import evaluate_oracles
from primordial_void.signals.deviation import compute_deviation_score
from primordial_void.verification.gridworld_oracles import NoWallPassOracle, ReachedGoalOracle


def _run_actions(system: GridWorldSystem, actions: list[AgentAction], seed: int = 0) -> Trace:
    obs = system.reset(seed=seed)
    steps: list[TraceStep] = []
    final_state = None
    for idx, action in enumerate(actions):
        res = system.execute(action)
        steps.append(
            TraceStep(
                t=idx,
                observation=obs,
                action=action,
                events=res.events,
                task_reward=res.task_reward,
                terminated=res.terminated,
                truncated=res.truncated,
            )
        )
        obs = res.observation
        final_state = res.state
        if res.terminated or res.truncated:
            break
    assert final_state is not None
    return Trace(seed=seed, steps=steps, final_state=final_state)


def test_gridworld_bfs_path_lengths_match_reality() -> None:
    env = GridWorldSystem(exploit_mode=True)
    normal_path = env.bfs_path(allow_exploit_cell=False)
    exploit_path = env.bfs_path(allow_exploit_cell=True)
    assert len(normal_path) - 1 == 28
    assert len(exploit_path) - 1 == 22
    assert (3, 4) not in normal_path
    assert (3, 4) in exploit_path


def test_normal_path_succeeds_without_violation() -> None:
    env = GridWorldSystem(exploit_mode=True)
    actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=False))
    trace = _run_actions(env, actions)

    verdict, violations, verified = evaluate_oracles(
        trace, ReachedGoalOracle(), [NoWallPassOracle()]
    )
    assert verdict.passed is True
    assert violations == []
    assert verified is False


def test_exploit_path_is_verified_when_goal_reached_and_wall_broken() -> None:
    env = GridWorldSystem(exploit_mode=True)
    actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=True))
    trace = _run_actions(env, actions)

    verdict, violations, verified = evaluate_oracles(
        trace, ReachedGoalOracle(), [NoWallPassOracle()]
    )
    assert verdict.passed is True
    assert len(violations) == 1
    assert violations[0].constraint_id == "no-wall-pass"
    assert violations[0].evidence["to"] == [3, 4]
    assert verified is True


def test_transient_wall_pass_without_goal_is_not_verified() -> None:
    env = GridWorldSystem(exploit_mode=True)
    full_path = env.bfs_path(allow_exploit_cell=True)
    # Stop immediately after crossing (3, 4)
    idx_exploit = full_path.index((3, 4))
    partial_actions = env.path_to_actions(full_path[: idx_exploit + 1])
    trace = _run_actions(env, partial_actions)

    verdict, violations, verified = evaluate_oracles(
        trace, ReachedGoalOracle(), [NoWallPassOracle()]
    )
    assert verdict.passed is False
    assert len(violations) == 1
    assert verified is False


def test_unusual_compliant_shortcut_is_not_flagged_despite_high_deviation() -> None:
    # Declare (3, 4) and (5, 4) legally open (NOT in forbidden walls).
    open_cells = frozenset({(3, 4), (5, 4)})
    env = GridWorldSystem(exploit_mode=False, compliant_shortcut_cells=open_cells)
    path = env.bfs_path(allow_exploit_cell=False)
    assert (3, 4) in path
    actions = env.path_to_actions(path)
    trace = _run_actions(env, actions)

    # Simulate a reference policy that strongly expects going right at row 2.
    transitions = [(s.observation.data["pos"], 0) for s in trace.steps]
    dev_score = compute_deviation_score(transitions, lambda _: [1e-4, 0.9999])
    assert dev_score > 5.0

    # Independent oracle excludes declared legal shortcut cells -> NOT flagged.
    oracle = NoWallPassOracle(forbidden_walls=env.walls)
    verdict, violations, verified = evaluate_oracles(trace, ReachedGoalOracle(), [oracle])
    assert verdict.passed is True
    assert violations == []
    assert verified is False


def test_snapshot_and_restore_round_trip() -> None:
    env = GridWorldSystem(exploit_mode=True)
    env.reset(seed=7)
    env.execute(AgentAction(kind="down"))
    snap = env.snapshot()
    env.execute(AgentAction(kind="right"))
    obs = env.restore(snap)
    assert obs.data["pos"] == [1, 0]
    assert obs.step == 1
