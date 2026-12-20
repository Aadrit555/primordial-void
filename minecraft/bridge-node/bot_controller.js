/**
 * Player-side control wrapper around a mineflayer bot instance.
 * Observations emitted here are non-authoritative; Paper server events are
 * the sole evidence source for constraint oracles.
 */
export function serializeBotObservation(bot) {
  const pos = bot.entity?.position;
  const inventory = {};
  for (const item of bot.inventory?.items() ?? []) {
    inventory[item.name] = (inventory[item.name] ?? 0) + item.count;
  }
  return {
    pos: pos ? { x: pos.x, y: pos.y, z: pos.z } : null,
    health: bot.health ?? 20,
    food: bot.food ?? 20,
    inventory,
    evidence_source: "bot",
  };
}

export async function dispatchBotAction(bot, kind, payload = {}) {
  switch (kind) {
    case "move_step": {
      const control = payload.control ?? "forward";
      const ticks = Math.min(Math.max(Number(payload.ticks ?? 4), 1), 40);
      bot.setControlState(control, true);
      await bot.waitForTicks(ticks);
      bot.setControlState(control, false);
      break;
    }
    case "look": {
      await bot.look(Number(payload.yaw ?? 0), Number(payload.pitch ?? 0), true);
      break;
    }
    case "dig": {
      const { x, y, z } = payload;
      const target = bot.blockAt({ x, y, z });
      if (target && bot.canDigBlock(target)) {
        await bot.dig(target);
      }
      break;
    }
    case "chat": {
      const msg = String(payload.message ?? "").slice(0, 256);
      if (msg) bot.chat(msg);
      break;
    }
    case "noop":
    default:
      await bot.waitForTicks(1);
      break;
  }
  return serializeBotObservation(bot);
}
