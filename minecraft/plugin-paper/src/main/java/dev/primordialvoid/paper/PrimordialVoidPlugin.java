package dev.primordialvoid.paper;

import java.util.Objects;
import org.bukkit.Bukkit;
import org.bukkit.World;
import org.bukkit.plugin.java.JavaPlugin;

/** Entrypoint for the Primordial Void Paper 1.21.4 companion plugin. */
public final class PrimordialVoidPlugin extends JavaPlugin {
    private DisplayOverlayRenderer displayRenderer;
    private ParticleOverlayRenderer particleRenderer;
    private EventEmitterListener eventListener;

    @Override
    public void onEnable() {
        this.displayRenderer = new DisplayOverlayRenderer();
        this.particleRenderer = new ParticleOverlayRenderer(this);
        this.eventListener = new EventEmitterListener();

        int swept = displayRenderer.sweepAllOrphans();
        if (swept > 0) {
            getLogger().info("Swept " + swept + " orphaned pv:* overlay entities on enable.");
        }

        getServer().getPluginManager().registerEvents(eventListener, this);
        Objects.requireNonNull(getCommand("pv"))
            .setExecutor(new PvCommand(displayRenderer, particleRenderer));

        for (World world : Bukkit.getWorlds()) {
            WorldResetManager.freezeEnvironment(world);
        }
        getLogger().info("PrimordialVoid Paper plugin enabled (127.0.0.1 sandbox mode).");
    }

    @Override
    public void onDisable() {
        if (particleRenderer != null) {
            particleRenderer.stop();
        }
        if (displayRenderer != null) {
            int swept = displayRenderer.sweepAllOrphans();
            getLogger().info("Swept " + swept + " pv:* overlay entities on disable.");
        }
    }

    public DisplayOverlayRenderer getDisplayRenderer() {
        return displayRenderer;
    }

    public EventEmitterListener getEventListener() {
        return eventListener;
    }
}
