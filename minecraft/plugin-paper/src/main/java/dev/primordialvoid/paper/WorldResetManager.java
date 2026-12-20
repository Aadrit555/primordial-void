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
        // Paper 26.3 throws IllegalArgumentException on dimensions without a world clock (e.g. Nether/End)
        if (world.getEnvironment() == World.Environment.NORMAL) {
            try {
                world.setTime(6000L);
            } catch (IllegalArgumentException ignored) {
                // World has no clock; leave time untouched.
            }
        }
        world.setStorm(false);
        world.setThundering(false);
    }
}
