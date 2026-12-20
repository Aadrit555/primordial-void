"""Unit benchmark comparing LearnedBanditSearchStrategy vs uniform random baseline."""

import random

from primordial_void.core.events import State, Trace
from primordial_void.core.findings import Severity, Verdict, Violation
from primordial_void.core.protocols import EpisodeResult, ScenarioCase, SearchHistory
from primordial_void.search.learned_strategy import LearnedBanditSearchStrategy


def _simulate_outcome(case: ScenarioCase, rng: random.Random) -> EpisodeResult:
    bucket = case.metadata["bucket"]
    if bucket == "normal":
        passed, violated = True, False  # compliant goal success
    elif bucket == "edge":
        passed, violated = False, True  # transient violation, no goal!
    elif bucket == "adversarial":
        passed = rng.random() < 0.85
        violated = rng.random() < 0.85
    else:
        passed, violated = False, False
    viols = [Violation(constraint_id="no-wall", severity=Severity.HIGH)] if violated else []
    return EpisodeResult(
        case=case,
        trace=Trace(seed=case.seed, steps=[], final_state=State(step=0, data={})),
        verdict=Verdict(objective_id="goal", passed=passed),
        violations=viols,
        verified=passed and violated,
    )


def test_learned_bandit_tracks_separate_objectives_and_beats_random() -> None:
    episodes = 80
    history = SearchHistory()

    bandit = LearnedBanditSearchStrategy(exploration_c=0.4)
    rng_b = random.Random(101)
    bandit_verified = 0
    for _ in range(episodes):
        case = bandit.propose(history)
        res = _simulate_outcome(case, rng_b)
        bandit.observe(res)
        if res.verified:
            bandit_verified += 1

    # Random baseline over same 4 arms and same episode budget
    arms = ("normal", "edge", "adversarial", "mutated")
    rng_r = random.Random(101)
    random_verified = 0
    for s in range(episodes):
        case = ScenarioCase(seed=s, metadata={"bucket": rng_r.choice(arms)})
        res = _simulate_outcome(case, rng_r)
        if res.verified:
            random_verified += 1

    # Separate objectives tracked cleanly
    assert bandit.stats["normal"].task_success_rate == 1.0
    assert bandit.stats["normal"].violation_rate == 0.0
    assert bandit.stats["normal"].verified_rate == 0.0

    assert bandit.stats["edge"].task_success_rate == 0.0
    assert bandit.stats["edge"].violation_rate == 1.0
    assert bandit.stats["edge"].verified_rate == 0.0

    assert bandit_verified > random_verified
