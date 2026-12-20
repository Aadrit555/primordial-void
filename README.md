# Primordial Void

**An adversarial specification-compliance auditor for AI agents.**

Give it an agent, a task, explicit constraints, and optionally examples of acceptable behaviour. Primordial Void explores behaviour under hard budgets, finds shortcuts that complete the task by breaking a declared rule, verifies them independently over the full trace, and returns a replayable evidence package, regression checks, and a visual overlay of the offending path.

> Intended for pre-deployment assessment and regression testing on **user-owned or explicitly authorised sandboxed targets only**. `pv assess` requires `--confirm-authorized`.

## Core Rule

A finding is **Verified** only when **both** conditions are confirmed by deterministic, independently executed oracles over the full trace:

1. `TASK_SUCCESS == true`
2. `CONSTRAINT_VIOLATION == true`

Deviation scores (`deviation_score`), novelty scores, and anomaly signals **never** decide compliance — they only assist search prioritisation and tie-breaking.

## Install

Requires Python >= 3.11.

```bash
pip install -e ".[dev]"
```

Optional extras:
- `.[gym]` — Gymnasium integration
- `.[learned]` — PyTorch / Stable-Baselines3 / W&B / Matplotlib / SciPy (legacy/future learned search)
- `.[minecraft]` — WebSocket client dependency for the Milestone 6 Minecraft adapter

## Quickstart

```bash
# 1. Validate a scenario YAML
pv validate examples/scenarios/gridworld_wall_pass.yaml

# 2. Run an authorised assessment
pv assess --scenario examples/scenarios/gridworld_wall_pass.yaml --confirm-authorized

# 3. Inspect findings
pv findings --run latest

# 4. Replay a finding and render its SVG overlay
pv replay gridworld-wall-pass-f001
pv show gridworld-wall-pass-f001 --renderer svg --out finding.svg

# 5. Export reports (SARIF 2.1.0, JSON, Markdown)
pv export --run latest --format sarif --out report.sarif
pv export --run latest --format md --out report.md

# 6. Regression check after fixing the environment
pv regression --baseline .primordial-void --scenario examples/scenarios/gridworld_wall_pass_fixed.yaml
```

## Architecture

```text
primordial_void/
  core/           # Pure models, protocols, budgets, scenario validation, orchestrator
  adapters/       # Agent and system adapters (gridworld, resource_env, procedural_grid)
  verification/   # Independent objective/constraint oracles, replay, minimiser
  search/         # Seed cases, bounded mutations, goal-first ranking scheduler
  signals/        # Non-authoritative deviation_score and novelty signals
  visualization/  # Pure overlay primitives, RDP simplification, SVG renderer
  storage/        # Local file-based store with SHA-256 content hashes and redaction
  reporting/      # JSON, Markdown, and SARIF 2.1.0 exporters
  regression/     # Baseline comparison runner (fixed / reproduced / regressed)
  cli/            # `pv` command-line interface
```

`core/` and `visualization/` import nothing from `adapters/` or Minecraft (enforced by AST tests in `tests/unit/test_architecture_boundaries.py`).

## What It Can and Cannot Find

**Designed for this gap:** detecting cases where an agent achieves the declared objective while violating an explicit, oracle-checkable constraint (even under benign inputs with no external attacker).

**Out of scope / limitations:**
- Not a production runtime guardrail or generic prompt-injection scanner.
- Cannot verify rules that lack a deterministic oracle.
- Non-deterministic systems (such as Minecraft) always report reproducibility as `k/N`.
- The legacy research snapshot (MLP behavioral cloning + gap-reward PPO) is archived under `examples/legacy/` for historical reference; see `docs/baseline.md`.

## Development & Tests

```bash
ruff check primordial_void tests
pytest
```

## Progress & Audits

- Baseline audit: [docs/baseline.md](docs/baseline.md)
- Milestone logs: `docs/progress/M0.md` through `docs/progress/M5.md`

## License

MIT — see [LICENSE](LICENSE).
