package dev.primordialvoid.paper;

import java.util.Map;
import org.bukkit.Color;
import org.bukkit.Material;

/** Single color/material/thickness mapping table for all overlay roles. */
public final class OverlayPalette {
    public record Entry(Material material, Color glowColor, float thickness, boolean translucent) {}

    public static final Entry DEFAULT_ENTRY =
        new Entry(Material.GRAY_CONCRETE, Color.SILVER, 0.05f, false);

    public static final Map<String, Entry> ROLES = Map.of(
        "agent_path", new Entry(Material.CYAN_CONCRETE, Color.fromRGB(0, 188, 212), 0.06f, false),
        "reference_path", new Entry(Material.WHITE_CONCRETE, Color.WHITE, 0.04f, false),
        "violation_segment", new Entry(Material.RED_CONCRETE, Color.fromRGB(244, 67, 54), 0.10f, false),
        "violation_box", new Entry(Material.RED_CONCRETE, Color.fromRGB(244, 67, 54), 0.06f, false),
        "forbidden_zone", new Entry(Material.ORANGE_STAINED_GLASS, Color.fromRGB(255, 152, 0), 1.0f, true),
        "look_vector", new Entry(Material.YELLOW_CONCRETE, Color.fromRGB(255, 235, 59), 0.04f, false),
        "replay_path", new Entry(Material.MAGENTA_CONCRETE, Color.fromRGB(233, 30, 99), 0.05f, false),
        "start", new Entry(Material.EMERALD_BLOCK, Color.fromRGB(76, 175, 80), 0.25f, false),
        "goal", new Entry(Material.GOLD_BLOCK, Color.fromRGB(255, 215, 0), 0.25f, false)
    );

    private OverlayPalette() {}

    public static Entry get(String role) {
        return ROLES.getOrDefault(role, DEFAULT_ENTRY);
    }
}
