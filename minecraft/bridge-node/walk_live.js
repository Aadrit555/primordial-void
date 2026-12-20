/**
 * Connects a real mineflayer bot (`pv_agent`) to the local Paper 26.3 sandbox,
 * walks step-by-step across the world, and draws the REAL walked path live via
 * the Paper plugin's http://127.0.0.1:8765/rpc overlay endpoint.
 */
import mineflayer from "mineflayer";
import { assertLoopbackHost } from "./protocol.js";

const MC_HOST = process.env.PV_MC_HOST ?? "127.0.0.1";
const MC_PORT = Number(process.env.PV_MC_PORT ?? 25565);
const MC_VERSION = process.env.PV_MC_VERSION || false; // false = auto-detect
const BOT_NAME = process.env.PV_BOT_NAME ?? "pv_agent";
const RPC_URL = process.env.PV_RPC_URL ?? "http://127.0.0.1:8765/rpc";

assertLoopbackHost(MC_HOST);

console.log(`[pv-bot] Connecting ${BOT_NAME} to ${MC_HOST}:${MC_PORT} (version=${MC_VERSION || "auto"})...`);

const bot = mineflayer.createBot({
  host: MC_HOST,
  port: MC_PORT,
  username: BOT_NAME,
  version: MC_VERSION,
  auth: "offline",
});

const timeout = setTimeout(() => {
  console.error("[pv-bot] Timed out waiting for spawn (15s).");
  try { bot.quit(); } catch {}
  process.exit(2);
}, 15000);

bot.on("kicked", (reason) => console.error("[pv-bot] Kicked:", reason));
bot.on("error", (err) => {
  clearTimeout(timeout);
  console.error("[pv-bot] Error:", err.message);
  process.exit(1);
});

async function drawPath(points, session = "bot_walk") {
  const payload = {
    jsonrpc: "2.0",
    id: 1,
    method: "overlay.show",
    params: {
      session,
      primitives: [
        {
          kind: "polyline",
          role: "agent_path",
          points: points.map((p) => ({ x: p.x, y: p.y + 0.5, z: p.z })),
        },
        {
          kind: "marker",
          role: "start",
          pos: { x: points[0].x, y: points[0].y + 0.5, z: points[0].z },
        },
        {
          kind: "marker",
          role: "goal",
          pos: {
            x: points[points.length - 1].x,
            y: points[points.length - 1].y + 0.5,
            z: points[points.length - 1].z,
          },
        },
      ],
    },
  };
  const res = await fetch(RPC_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return res.json();
}

bot.once("spawn", async () => {
  clearTimeout(timeout);
  console.log(`[pv-bot] SPAWNED at ${bot.entity.position} (protocol version=${bot.version})`);
  const pts = [{ ...bot.entity.position }];
  try {
    const legs = [
      { yaw: 0, ticks: 25 },
      { yaw: Math.PI / 2, ticks: 25 },
      { yaw: Math.PI, ticks: 25 },
      { yaw: -Math.PI / 2, ticks: 25 },
    ];
    for (const leg of legs) {
      await bot.look(leg.yaw, 0, true);
      bot.setControlState("forward", true);
      await bot.waitForTicks(leg.ticks);
      bot.setControlState("forward", false);
      const p = bot.entity.position;
      pts.push({ x: p.x, y: p.y, z: p.z });
      console.log(`[pv-bot] Step -> (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)})`);
      await drawPath(pts);
    }
    console.log(`[pv-bot] Walk complete! ${pts.length} waypoints rendered as 'bot_walk'.`);
    console.log("[pv-bot] Run '/pv clear bot_walk' in Minecraft to remove the path.");
  } finally {
    bot.quit();
    process.exit(0);
  }
});
