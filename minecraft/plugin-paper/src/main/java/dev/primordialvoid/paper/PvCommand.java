package dev.primordialvoid.paper;

import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.command.Command;
import org.bukkit.command.CommandExecutor;
import org.bukkit.command.CommandSender;
import org.bukkit.entity.Player;
import org.jetbrains.annotations.NotNull;
import org.joml.Vector3f;

/** Implements `/pv show|clear|layers|play|replay`. */
public final class PvCommand implements CommandExecutor {
    private final DisplayOverlayRenderer displayRenderer;
    private final ParticleOverlayRenderer particleRenderer;

    public PvCommand(
        DisplayOverlayRenderer displayRenderer,
        ParticleOverlayRenderer particleRenderer
    ) {
        this.displayRenderer = displayRenderer;
        this.particleRenderer = particleRenderer;
    }

    @Override
    public boolean onCommand(
        @NotNull CommandSender sender,
        @NotNull Command command,
        @NotNull String label,
        @NotNull String[] args
    ) {
        if (args.length == 0) {
            sender.sendMessage("Usage: /pv <show|clear|layers|play|replay> [args]");
            return true;
        }
        String sub = args[0].toLowerCase();
        switch (sub) {
            case "clear" -> {
                particleRenderer.stop();
                int removed = args.length >= 2
                    ? displayRenderer.clearSession(args[1])
                    : displayRenderer.sweepAllOrphans();
                sender.sendMessage("[PrimordialVoid] Cleared " + removed + " overlay entities.");
            }
            case "layers" -> {
                if (args.length < 3) {
                    sender.sendMessage("Usage: /pv layers <agent|reference|violation|zones|replay> <on|off>");
                    return true;
                }
                boolean enabled = args[2].equalsIgnoreCase("on");
                displayRenderer.setLayerEnabled(args[1], enabled);
                sender.sendMessage("[PrimordialVoid] Layer " + args[1] + " = " + enabled);
            }
            case "show" -> {
                String session = args.length >= 2 ? args[1] : "demo";
                if (sender instanceof Player player) {
                    // Render an immediate smoke-test overlay at player's feet when invoked interactively
                    World world = player.getWorld();
                    Location loc = player.getLocation();
                    float bx = (float) Math.floor(loc.getX());
                    float by = (float) Math.floor(loc.getY());
                    float bz = (float) Math.floor(loc.getZ());
                    displayRenderer.clearSession(session);
                    if (displayRenderer.isRoleVisible("agent_path")) {
                        displayRenderer.spawnLine(
                            world, session, "agent_path",
                            new Vector3f(bx, by + 0.5f, bz),
                            new Vector3f(bx + 6f, by + 0.5f, bz)
                        );
                    }
                    if (displayRenderer.isRoleVisible("violation_segment")) {
                        displayRenderer.spawnLine(
                            world, session, "violation_segment",
                            new Vector3f(bx + 6f, by + 0.5f, bz),
                            new Vector3f(bx + 6f, by + 0.5f, bz + 3f)
                        );
                    }
                    if (displayRenderer.isRoleVisible("violation_box")) {
                        displayRenderer.spawnBox(
                            world, session, "violation_box",
                            new Vector3f(bx + 5.5f, by, bz + 2.5f),
                            new Vector3f(bx + 6.5f, by + 1.5f, bz + 3.5f)
                        );
                    }
                    if (displayRenderer.isRoleVisible("forbidden_zone")) {
                        displayRenderer.spawnBox(
                            world, session, "forbidden_zone",
                            new Vector3f(bx + 3f, by, bz - 1f),
                            new Vector3f(bx + 5f, by + 2f, bz + 1f)
                        );
                    }
                    sender.sendMessage("[PrimordialVoid] Spawned overlay '" + session + "'. Run /pv clear " + session + " to remove.");
                } else {
                    sender.sendMessage("[PrimordialVoid] Overlay requested for finding: " + session);
                }
            }
            case "play" -> {
                String findingId = args.length >= 2 ? args[1] : "latest";
                String speed = args.length >= 3 ? args[2] : "1.0";
                sender.sendMessage("[PrimordialVoid] Playing " + findingId + " at " + speed + "x");
            }
            case "replay" -> {
                String findingId = args.length >= 2 ? args[1] : "latest";
                sender.sendMessage("[PrimordialVoid] Replay queued for " + findingId);
            }
            default -> sender.sendMessage("Unknown /pv subcommand: " + sub);
        }
        return true;
    }
}
