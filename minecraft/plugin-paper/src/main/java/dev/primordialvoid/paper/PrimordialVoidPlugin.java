package dev.primordialvoid.paper;

import java.util.Objects;
import org.bukkit.Bukkit;
import org.bukkit.World;
import org.bukkit.plugin.java.JavaPlugin;

/** Entrypoint for the Primordial Void Paper 26.3 companion plugin. */
public final class PrimordialVoidPlugin extends JavaPlugin {
    private static final int DEFAULT_RPC_PORT = 8765;

    private DisplayOverlayRenderer displayRenderer;
    private ParticleOverlayRenderer particleRenderer;
    private EventEmitterListener eventListener;
    private RpcHttpServer rpcServer;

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

        int port = Integer.getInteger("pv.rpc.port", DEFAULT_RPC_PORT);
        this.rpcServer = new RpcHttpServer(this, displayRenderer, eventListener, port);
        try {
            this.rpcServer.start();
            getLogger().info("RPC server listening on http://127.0.0.1:" + port + "/rpc");
        } catch (Exception e) {
            getLogger().severe("Failed to start RPC server on 127.0.0.1:" + port + ": " + e.getMessage());
        }
        getLogger().info("PrimordialVoid Paper 26.3 plugin enabled (127.0.0.1 sandbox mode).");
    }

    @Override
    public void onDisable() {
        if (rpcServer != null) {
            rpcServer.stop();
        }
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
