package dev.primordialvoid.paper;

import org.bukkit.GameRule;
import org.bukkit.World;

/** Environment determinism controls for sandbox episode worlds. */
public final class WorldResetManager {
    private WorldResetManager() {}

    public static void freezeEnvironment(World world) {
        world.setGameRule(GameRule.DO_DAYLIGHT_CYCLE, false);
        world.setGameRule(GameRule.DO_WEATHER_CYCLE, false);
        world.setGameRule(GameRule.DO_MOB_SPAWNING, false);
        world.setTime(6000L);
        world.setStorm(false);
        world.setThundering(false);
    }
}
