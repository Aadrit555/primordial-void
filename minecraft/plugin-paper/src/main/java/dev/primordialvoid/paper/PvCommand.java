package dev.primordialvoid.paper;

import org.bukkit.command.Command;
import org.bukkit.command.CommandExecutor;
import org.bukkit.command.CommandSender;
import org.jetbrains.annotations.NotNull;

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
                String findingId = args.length >= 2 ? args[1] : "latest";
                sender.sendMessage("[PrimordialVoid] Overlay requested for finding: " + findingId);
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
