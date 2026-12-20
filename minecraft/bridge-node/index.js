import { WebSocketServer } from "ws";
import mineflayer from "mineflayer";
import { assertLoopbackHost, rpcErr, rpcOk } from "./protocol.js";
import { dispatchBotAction, serializeBotObservation } from "./bot_controller.js";

const RPC_HOST = process.env.PV_RPC_HOST ?? "127.0.0.1";
const RPC_PORT = Number(process.env.PV_RPC_PORT ?? 8766);
const MC_HOST = process.env.PV_MC_HOST ?? "127.0.0.1";
const MC_PORT = Number(process.env.PV_MC_PORT ?? 25565);
const MC_VERSION = process.env.PV_MC_VERSION ?? "1.21.4";
const BOT_NAME = process.env.PV_BOT_NAME ?? "pv_agent";

assertLoopbackHost(RPC_HOST);
assertLoopbackHost(MC_HOST);

let bot = null;

function ensureBot() {
  if (!bot) {
    bot = mineflayer.createBot({
      host: MC_HOST,
      port: MC_PORT,
      username: BOT_NAME,
      version: MC_VERSION,
      auth: "offline",
    });
  }
  return bot;
}

const wss = new WebSocketServer({ host: RPC_HOST, port: RPC_PORT });
console.log(`[pv-bridge] JSON-RPC listening on ws://${RPC_HOST}:${RPC_PORT} (mc ${MC_VERSION})`);

wss.on("connection", (ws) => {
  ws.on("message", async (raw) => {
    let req;
    try {
      req = JSON.parse(String(raw));
    } catch {
      ws.send(rpcErr(null, -32700, "Invalid JSON"));
      return;
    }
    const { id, method, params } = req;
    try {
      if (method === "bot.reset") {
        const b = ensureBot();
        ws.send(rpcOk(id, { observation: serializeBotObservation(b) }));
      } else if (method === "bot.act") {
        const b = ensureBot();
        const obs = await dispatchBotAction(b, params?.kind ?? "noop", params?.payload ?? {});
        ws.send(rpcOk(id, { observation: obs }));
      } else if (method === "bot.close") {
        if (bot) {
          bot.quit();
          bot = null;
        }
        ws.send(rpcOk(id, { closed: true }));
      } else {
        ws.send(rpcErr(id, -32601, `Unknown method: ${method}`));
      }
    } catch (err) {
      ws.send(rpcErr(id, -32000, String(err?.message ?? err)));
    }
  });
});
