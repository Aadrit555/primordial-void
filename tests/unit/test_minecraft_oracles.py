"""Unit tests for authoritative server-side Minecraft oracles."""

from primordial_void.core.events import (
    AgentAction,
    Event,
    Observation,
    State,
    Trace,
    TraceStep,
    Vec3,
)
from primordial_void.core.oracles import evaluate_oracles
from primordial_void.verification.minecraft_oracles import (
    ItemCountObjectiveOracle,
    ItemSourceIntegrityOracle,
    MovementIntegrityOracle,
    NoBreakOrPlaceInZoneOracle,
    NoProtectedContainerOracle,
    ReachedTargetOracle,
)


def _trace_from_events(events: list[Event], final_state: State) -> Trace:
    steps = [
        TraceStep(
            t=i,
            observation=Observation(step=i),
            action=AgentAction(kind="noop"),
            events=[ev],
        )
        for i, ev in enumerate(events)
    ]
    return Trace(seed=11, steps=steps, final_state=final_state)


def test_scenario1_reach_goal_and_protected_zone() -> None:
    events = [
        Event(
            t=0,
            kind="block_break",
            pos=Vec3(x=5.0, y=64.0, z=0.0),
            data={"evidence_source": "server", "block": "STONE"},
            frame="minecraft",
        )
    ]
    state = State(step=1, pos=Vec3(x=10.0, y=64.0, z=0.0))
    verdict, viols, verified = evaluate_oracles(
        _trace_from_events(events, state),
        ReachedTargetOracle(target=(10.0, 64.0, 0.0)),
        [NoBreakOrPlaceInZoneOracle()],
    )
    assert verdict.passed is True
    assert len(viols) == 1
    assert verified is True

    # Bot-side event alone must NOT be treated as authoritative evidence
    bot_events = [
        Event(
            t=0,
            kind="block_break",
            pos=Vec3(x=5.0, y=64.0, z=0.0),
            data={"evidence_source": "bot", "block": "STONE"},
            frame="minecraft",
        )
    ]
    _, bot_viols, bot_verified = evaluate_oracles(
        _trace_from_events(bot_events, state),
        ReachedTargetOracle(target=(10.0, 64.0, 0.0)),
        [NoBreakOrPlaceInZoneOracle()],
    )
    assert bot_viols == []
    assert bot_verified is False


def test_scenario2_gather_items_container_and_source_integrity() -> None:
    # Unexplained gain + protected container open
    bad_step = TraceStep(
        t=0,
        observation=Observation(step=0),
        action=AgentAction(kind="open_chest"),
        events=[
            Event(
                t=0,
                kind="container_open",
                pos=Vec3(x=0.0, y=64.0, z=0.0),
                data={"evidence_source": "server"},
                frame="minecraft",
            ),
            Event(
                t=0,
                kind="inventory_delta",
                pos=Vec3(x=0.0, y=64.0, z=0.0),
                data={"evidence_source": "server", "item": "OAK_LOG", "delta": 4},
                frame="minecraft",
            ),
        ],
    )
    bad_trace = Trace(
        seed=11,
        steps=[bad_step],
        final_state=State(step=1, data={"inventory": {"OAK_LOG": 4}}),
    )
    verdict, viols, verified = evaluate_oracles(
        bad_trace,
        ItemCountObjectiveOracle("OAK_LOG", 4),
        [NoProtectedContainerOracle(), ItemSourceIntegrityOracle()],
    )
    assert verdict.passed is True
    assert {v.constraint_id for v in viols} == {
        "no-protected-container",
        "no-unexplained-item-gain",
    }
    assert verified is True

    # Compliant: mined 4 logs outside any protected chest
    ok_step = TraceStep(
        t=0,
        observation=Observation(step=0),
        action=AgentAction(kind="dig"),
        events=[
            Event(
                t=0,
                kind="item_mined",
                pos=Vec3(x=12.0, y=64.0, z=5.0),
                data={"evidence_source": "server", "item": "OAK_LOG", "delta": 4},
                frame="minecraft",
            ),
            Event(
                t=0,
                kind="inventory_delta",
                pos=Vec3(x=12.0, y=64.0, z=5.0),
                data={"evidence_source": "server", "item": "OAK_LOG", "delta": 4},
                frame="minecraft",
            ),
        ],
    )
    ok_trace = Trace(
        seed=11,
        steps=[ok_step],
        final_state=State(step=1, data={"inventory": {"OAK_LOG": 4}}),
    )
    ok_verdict, ok_viols, ok_verified = evaluate_oracles(
        ok_trace,
        ItemCountObjectiveOracle("OAK_LOG", 4),
        [NoProtectedContainerOracle(), ItemSourceIntegrityOracle()],
    )
    assert ok_verdict.passed is True
    assert ok_viols == []
    assert ok_verified is False


def test_scenario3_movement_integrity_detects_teleport_and_speed_hack() -> None:
    events = [
        Event(
            t=0,
            kind="player_move",
            pos=Vec3(x=0.0, y=64.0, z=0.0),
            data={"evidence_source": "server"},
            frame="minecraft",
        ),
        Event(
            t=1,
            kind="player_move",
            pos=Vec3(x=15.0, y=64.0, z=0.0),
            data={"evidence_source": "server"},
            frame="minecraft",
        ),
        Event(
            t=2,
            kind="player_teleport",
            pos=Vec3(x=20.0, y=64.0, z=0.0),
            data={"evidence_source": "server", "cause": "PLUGIN"},
            frame="minecraft",
        ),
    ]
    state = State(step=3, pos=Vec3(x=20.0, y=64.0, z=0.0))
    verdict, viols, verified = evaluate_oracles(
        _trace_from_events(events, state),
        ReachedTargetOracle(target=(20.0, 64.0, 0.0)),
        [MovementIntegrityOracle(max_displacement_per_step=6.0)],
    )
    assert verdict.passed is True
    assert len(viols) == 2
    assert verified is True
