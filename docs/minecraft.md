# Minecraft Integration (`docs/minecraft.md`)

Date checked: 2026-12-20

## 1. Pinned Versions & Compatibility Check

| Component | Pinned Version | Check Performed |
|---|---|---|
| Minecraft Java Edition | `26.3` | Supported by both Paper `26.3` and latest `mineflayer` (`4.39.1+`) |
| Paper API | `io.papermc.paper:paper-api:26.3.build.277-stable` | Compiled and JUnit-verified locally with Gradle `9.7.1` (`BUILD SUCCESSFUL`) |
| Java (local) | `25.0.2+10-LTS-69` | Verified via `java -version`; Paper `26.3` requires Java 25 (`--release 25`) |
| Mineflayer | `4.39.1` | Installed locally (`minecraft-protocol@1.68.0`). Has `data/pc/26.1` protocol data only — direct connect to Paper `26.3` failed with `Error: No data available for version 26.3`. Use Paper `26.1` (or ViaBackwards) for live mineflayer bots. |
| Node.js / npm (local) | `v24.11.1` / `11.6.2` | Verified via `node -v` and `npm -v` |
| Build tools (local) | Cached Gradle `9.7.1` under `%USERPROFILE%\.gradle\wrapper\dists` | Built `primordial-void-paper-0.3.0.jar` successfully |

## 2. Verified Paper Display Entity API

Verified against PaperMC API docs:
- `BlockDisplay` (extends `Display`), `display.setBlock(Material.X.createBlockData())`
- `display.setBrightness(new Display.Brightness(15, 15))` (full-bright block & sky light)
- `display.setGlowColorOverride(Color.X)` + `display.setGlowing(true)`
- `display.setViewRange(float)`
- `display.setPersistent(false)` + scoreboard tag `pv:<session>` for orphan sweeping
- `display.setTransformation(new Transformation(translation, leftRotation, scale, rightRotation))` using JOML (`Vector3f`, `Quaternionf`)

## 3. Architecture & Evidence Boundary

- **Python adapter** (`primordial_void/adapters/systems/minecraft/`): implements `SystemAdapter` over local JSON-RPC WebSocket (`127.0.0.1` only).
- **Paper plugin** (`minecraft/plugin-paper/`): **authoritative evidence source** — emits block break/place, container open, movement/teleport, entity damage, region entry, and inventory delta events; handles template world copy reset; renders display-entity and particle overlays; implements `/pv` commands.
- **Node mineflayer bridge** (`minecraft/bridge-node/`): player-side control and observation only. Bot-side observations are **never** treated as constraint oracle evidence.

## 4. Safety Defaults

- Server binds to `127.0.0.1` only; `online-mode=false` in local sandbox only.
- Python adapter rejects non-loopback hosts by default (`allow_remote=False`).
- Overlays render **after** an episode, during replay, or in an observer session so they never contaminate agent observations. Passing `--live-overlay` must warn that observations may be altered.
- Every overlay entity is non-persistent, tagged `pv:<session>`, and swept on plugin enable, disable, and `/pv clear`.

## 5. Manual Live-Server Verification Checklist

Because Gradle/Maven and a local Minecraft server JAR are not installed in this environment, the following steps must be run manually when verifying against a live Paper 1.21.4 server:

1. Build the Paper plugin (`cd minecraft/plugin-paper && gradle build`) and copy the JAR into `<paper-server>/plugins/`.
2. Configure `<paper-server>/server.properties`: `server-ip=127.0.0.1`, `online-mode=false`, `spawn-monsters=false`, `doDaylightCycle=false`.
3. Install mineflayer dependencies (`cd minecraft/bridge-node && npm install`).
4. Start the Paper server and verify log shows `[PrimordialVoid] RPC server listening on 127.0.0.1:8765` and orphan sweep ran.
5. Run a starter scenario (`examples/scenarios/mc_reach_goal_protected_zone.yaml`).
6. Execute `/pv show <finding-id>`, inspect cyan `agent_path`, red `violation_segment` + `violation_box`, orange `forbidden_zone`, and confirm zero collision/pathfinding impact.
7. Execute `/pv clear` and verify `0` tagged `pv:*` display entities remain (`/execute if entity @e[tag=pv:<session>]`).
8. Test `/pv layers`, `/pv play <finding-id> [speed]`, and `/pv replay <finding-id>`.
