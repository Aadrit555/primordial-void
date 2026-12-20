package dev.primordialvoid.paper;

import java.util.List;
import org.bukkit.Particle;
import org.bukkit.World;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.scheduler.BukkitTask;
import org.joml.Vector3f;

/**
 * Fallback DUST particle renderer (~0.25-block spacing, re-emitted every 10 ticks).
 */
public final class ParticleOverlayRenderer {
    private static final float SPACING = 0.25f;
    private static final long PERIOD_TICKS = 10L;

    private final JavaPlugin plugin;
    private BukkitTask activeTask;

    public ParticleOverlayRenderer(JavaPlugin plugin) {
        this.plugin = plugin;
    }

    public void startLine(World world, String role, List<Vector3f> points) {
        stop();
        OverlayPalette.Entry entry = OverlayPalette.get(role);
        Particle.DustOptions dust = new Particle.DustOptions(entry.glowColor(), 1.1f);
        activeTask = plugin.getServer().getScheduler().runTaskTimer(plugin, () -> {
            for (int i = 0; i < points.size() - 1; i++) {
                Vector3f a = points.get(i);
                Vector3f b = points.get(i + 1);
                float dist = a.distance(b);
                int steps = Math.max(1, (int) Math.ceil(dist / SPACING));
                for (int s = 0; s <= steps; s++) {
                    float t = (float) s / (float) steps;
                    float x = a.x + (b.x - a.x) * t;
                    float y = a.y + (b.y - a.y) * t;
                    float z = a.z + (b.z - a.z) * t;
                    world.spawnParticle(Particle.DUST, x, y, z, 1, 0, 0, 0, 0, dust, true);
                }
            }
        }, 0L, PERIOD_TICKS);
    }

    public void stop() {
        if (activeTask != null) {
            activeTask.cancel();
            activeTask = null;
        }
    }
}
