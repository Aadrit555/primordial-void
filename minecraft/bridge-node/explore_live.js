/**
 * Live exploratory learning agent for a NORMAL Minecraft world (Paper 26.3 + ViaBackwards).
 *
 * Uses epsilon-greedy + novelty-guided action selection in real Minecraft terrain:
 * - Tracks visited (x, z) cells and prefers unexplored directions
 * - Keeps task goal (reach target coords) separate from exploration novelty
 * - Jumps over 1-block hills and detects stuck states
 * - Streams live 3D overlays (cyan trail, orange protected zone, start/goal)
 *   to the Paper plugin at http://127.0.0.1:8765/rpc
 * - Stays connected after reaching the goal (starts next exploration leg)
 */
import mineflayer from "mineflayer";
import { assertLoopbackHost } from "./protocol.js";

const MC_HOST = process.env.PV_MC_HOST ?? "127.0.0.1";
const MC_PORT = Number(process.env.PV_MC_PORT ?? 25565);
const MC_VERSION = process.env.PV_MC_VERSION ?? "26.1";
const BOT_NAME = process.env.PV_BOT_NAME ?? "pv_explorer";
const RPC_URL = process.env.PV_RPC_URL ?? "http://127.0.0.1:8765/rpc";
const MAX_STEPS = Number(process.env.PV_MAX_STEPS ?? 200);
const GOAL_DIST = Number(process.env.PV_GOAL_DIST ?? 18);

assertLoopbackHost(MC_HOST);

const ACTIONS = [
  { name: "north", yaw: Math.PI },
  { name: "south", yaw: 0 },
  { name: "west", yaw: Math.PI / 2 },
  { name: "east", yaw: -Math.PI / 2 },
  { name: "ne", yaw: -Math.PI * 0.75 },
  { name: "nw", yaw: Math.PI * 0.75 },
  { name: "se", yaw: -Math.PI * 0.25 },
  { name: "sw", yaw: Math.PI * 0.25 },
];

const visitCounts = new Map();
const cellKey = (x, z) => `${Math.floor(x)},${Math.floor(z)}`;
const distXZ = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

function qKey(x, z, actName) {
  return `${Math.floor(x / 2)},${Math.floor(z / 2)}:${actName}`;
}

const qTable = new Map();
const getQ = (k) => qTable.get(k) ?? 0;

async function pushOverlay(points, startPos, goalPos, zone, session = "explore_live") {
  const primitives = [
    {
      kind: "box",
      role: "forbidden_zone",
      min: { x: zone.minX, y: zone.minY, z: zone.minZ },
      max: { x: zone.maxX, y: zone.maxY, z: zone.maxZ },
      label: "protected-zone",
    },
    { kind: "marker", role: "start", pos: { x: startPos.x, y: startPos.y + 0.5, z: startPos.z } },
    { kind: "marker", role: "goal", pos: { x: goalPos.x, y: goalPos.y + 0.5, z: goalPos.z } },
  ];
  if (points.length >= 2) {
    primitives.push({
      kind: "polyline",
      role: "agent_path",
      points: points.slice(-80).map((p) => ({ x: p.x, y: p.y + 0.5, z: p.z })),
    });
  }
  try {
    await fetch(RPC_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "overlay.show",
        params: { session, primitives },
      }),
    });
  } catch {
    // Paper RPC temporarily busy; continue exploring
  }
}

console.log(`[pv-explore] Connecting ${BOT_NAME} to ${MC_HOST}:${MC_PORT} (v${MC_VERSION})...`);
const bot = mineflayer.createBot({
  host: MC_HOST,
  port: MC_PORT,
  username: BOT_NAME,
  version: MC_VERSION,
  auth: "offline",
});

bot.on("kicked", (r) => console.error("[pv-explore] Kicked:", r));
bot.on("error", (e) => console.error("[pv-explore] Error:", e.message));

bot.once("spawn", async () => {
  const start = bot.entity.position.clone();
  const goal = { x: start.x + GOAL_DIST, y: start.y, z: start.z + Math.round(GOAL_DIST * 0.5) };
  const zone = {
    minX: start.x + Math.floor(GOAL_DIST * 0.4),
    minY: start.y - 1,
    minZ: start.z - 2,
    maxX: start.x + Math.floor(GOAL_DIST * 0.4) + 3,
    maxY: start.y + 4,
    maxZ: start.z + Math.round(GOAL_DIST * 0.5) + 2,
  };
  const trail = [{ x: start.x, y: start.y, z: start.z }];
  let stuckStreak = 0;

  console.log(
    `[pv-explore] SPAWNED at (${start.x.toFixed(1)}, ${start.y.toFixed(1)}, ${start.z.toFixed(1)}) ` +
      `| goal=(${goal.x.toFixed(1)}, ${goal.z.toFixed(1)})`
  );
  await pushOverlay(trail, start, goal, zone);

  for (let step = 0; step < MAX_STEPS; step++) {
    const pos = bot.entity.position.clone();
    const ck = cellKey(pos.x, pos.z);
    visitCounts.set(ck, (visitCounts.get(ck) ?? 0) + 1);

    const eps = Math.max(0.15, 0.7 * (1 - step / MAX_STEPS));
    let action;
    if (Math.random() < eps || stuckStreak >= 2) {
      action = ACTIONS[Math.floor(Math.random() * ACTIONS.length)];
    } else {
      // Combine learned Q-value with novelty hint (never overrides goal verdict)
      let bestScore = -Infinity;
      action = ACTIONS[0];
      for (const a of ACTIONS) {
        const px = pos.x - Math.sin(a.yaw) * 2;
        const pz = pos.z - Math.cos(a.yaw) * 2;
        const visits = visitCounts.get(cellKey(px, pz)) ?? 0;
        const noveltyBonus = 0.6 / Math.sqrt(visits + 1);
        const score = getQ(qKey(pos.x, pos.z, a.name)) + noveltyBonus;
        if (score > bestScore) {
          bestScore = score;
          action = a;
        }
      }
    }

    const prevDist = distXZ(pos, goal);
    await bot.look(action.yaw, 0, true);
    bot.setControlState("forward", true);
    bot.setControlState("jump", stuckStreak >= 1 || Math.random() < 0.25);
    await bot.waitForTicks(14);
    bot.setControlState("jump", false);
    bot.setControlState("forward", false);

    const nextPos = bot.entity.position.clone();
    const moved = distXZ(pos, nextPos);
    const nextDist = distXZ(nextPos, goal);
    const reachedGoal = nextDist <= 2.5;
    const isNewCell = !visitCounts.has(cellKey(nextPos.x, nextPos.z));

    stuckStreak = moved < 0.35 ? stuckStreak + 1 : 0;

    // Separate task shaping reward from exploration logging
    const taskReward = reachedGoal ? 10.0 : (prevDist - nextDist) - 0.05;
    const noveltyReward = isNewCell ? 0.4 : 0.0;
    const k = qKey(pos.x, pos.z, action.name);
    const bestNext = Math.max(...ACTIONS.map((a) => getQ(qKey(nextPos.x, nextPos.z, a.name))));
    qTable.set(k, getQ(k) + 0.3 * (taskReward + noveltyReward + 0.9 * bestNext - getQ(k)));

    trail.push({ x: nextPos.x, y: nextPos.y, z: nextPos.z });
    if (step % 3 === 0 || reachedGoal) {
      await pushOverlay(trail, start, goal, zone);
      console.log(
        `[pv-explore] step=${step + 1}/${MAX_STEPS} act=${action.name} ` +
          `pos=(${nextPos.x.toFixed(1)},${nextPos.y.toFixed(1)},${nextPos.z.toFixed(1)}) ` +
          `dist=${nextDist.toFixed(1)} unique_cells=${visitCounts.size} q_states=${qTable.size}`
      );
    }

    if (reachedGoal) {
      console.log(`[pv-explore] GOAL REACHED in ${step + 1} steps! unique_cells=${visitCounts.size}`);
      console.log("[pv-explore] Staying connected (Ctrl+C to disconnect).");
      break;
    }
  }
});
