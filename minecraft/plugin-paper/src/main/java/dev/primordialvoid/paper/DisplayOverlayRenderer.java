package dev.primordialvoid.paper;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.entity.BlockDisplay;
import org.bukkit.entity.Display;
import org.bukkit.entity.Entity;
import org.bukkit.util.Transformation;
import org.joml.Quaternionf;
import org.joml.Vector3f;

/**
 * Default in-world overlay renderer using Paper BlockDisplay entities.
 *
 * Hygiene guarantees:
 * - Every entity is non-persistent (`setPersistent(false)`).
 * - Every entity is tagged `pv:<session>` and `pv:overlay`.
 * - Orphan entities are swept on plugin enable, disable, and clear.
 * - BlockDisplay entities have zero collision and do not affect pathfinding.
 */
public final class DisplayOverlayRenderer {
    public static final String GLOBAL_TAG = "pv:overlay";
    private static final float DEFAULT_VIEW_RANGE = 4.0f;

    private final Map<String, List<UUID>> sessionEntities = new ConcurrentHashMap<>();
    private final Map<String, Boolean> layerEnabled = new HashMap<>(Map.of(
        "agent", true,
        "reference", true,
        "violation", true,
        "zones", true,
        "replay", true
    ));

    public void setLayerEnabled(String layer, boolean enabled) {
        layerEnabled.put(layer.toLowerCase(), enabled);
    }

    public boolean isRoleVisible(String role) {
        return switch (role) {
            case "agent_path", "start", "goal", "look_vector" -> layerEnabled.getOrDefault("agent", true);
            case "reference_path" -> layerEnabled.getOrDefault("reference", true);
            case "violation_segment", "violation_box" -> layerEnabled.getOrDefault("violation", true);
            case "forbidden_zone" -> layerEnabled.getOrDefault("zones", true);
            case "replay_path" -> layerEnabled.getOrDefault("replay", true);
            default -> true;
        };
    }

    public BlockDisplay spawnLine(World world, String session, String role, Vector3f p1, Vector3f p2) {
        OverlayPalette.Entry entry = OverlayPalette.get(role);
        LineTransform.Result tf = LineTransform.lineTransform(p1, p2, entry.thickness());
        Location loc = new Location(world, tf.origin().x, tf.origin().y, tf.origin().z);

        BlockDisplay entity = world.spawn(loc, BlockDisplay.class, display -> {
            display.setBlock(entry.material().createBlockData());
            display.setBrightness(new Display.Brightness(15, 15));
            display.setGlowColorOverride(entry.glowColor());
            display.setGlowing(true);
            display.setViewRange(DEFAULT_VIEW_RANGE);
            display.setPersistent(false);
            display.addScoreboardTag(GLOBAL_TAG);
            display.addScoreboardTag("pv:" + session);
            display.setTransformation(new Transformation(
                tf.translation(),
                tf.leftRotation(),
                tf.scale(),
                new Quaternionf()
            ));
        });
        sessionEntities.computeIfAbsent(session, k -> new ArrayList<>()).add(entity.getUniqueId());
        return entity;
    }

    public void spawnBox(World world, String session, String role, Vector3f min, Vector3f max) {
        OverlayPalette.Entry entry = OverlayPalette.get(role);
        if (entry.translucent()) {
            Location loc = new Location(world, min.x, min.y, min.z);
            Vector3f scale = new Vector3f(
                Math.max(0.05f, max.x - min.x),
                Math.max(0.05f, max.y - min.y),
                Math.max(0.05f, max.z - min.z)
            );
            BlockDisplay zone = world.spawn(loc, BlockDisplay.class, display -> {
                display.setBlock(entry.material().createBlockData());
                display.setBrightness(new Display.Brightness(15, 15));
                display.setGlowColorOverride(entry.glowColor());
                display.setGlowing(true);
                display.setViewRange(DEFAULT_VIEW_RANGE);
                display.setPersistent(false);
                display.addScoreboardTag(GLOBAL_TAG);
                display.addScoreboardTag("pv:" + session);
                display.setTransformation(new Transformation(
                    new Vector3f(0f, 0f, 0f),
                    new Quaternionf(),
                    scale,
                    new Quaternionf()
                ));
            });
            sessionEntities.computeIfAbsent(session, k -> new ArrayList<>()).add(zone.getUniqueId());
            return;
        }

        Vector3f c000 = new Vector3f(min.x, min.y, min.z);
        Vector3f c100 = new Vector3f(max.x, min.y, min.z);
        Vector3f c010 = new Vector3f(min.x, max.y, min.z);
        Vector3f c110 = new Vector3f(max.x, max.y, min.z);
        Vector3f c001 = new Vector3f(min.x, min.y, max.z);
        Vector3f c101 = new Vector3f(max.x, min.y, max.z);
        Vector3f c011 = new Vector3f(min.x, max.y, max.z);
        Vector3f c111 = new Vector3f(max.x, max.y, max.z);

        Vector3f[][] edges = {
            {c000, c100}, {c100, c101}, {c101, c001}, {c001, c000},
            {c010, c110}, {c110, c111}, {c111, c011}, {c011, c010},
            {c000, c010}, {c100, c110}, {c101, c111}, {c001, c011}
        };
        for (Vector3f[] edge : edges) {
            spawnLine(world, session, role, edge[0], edge[1]);
        }
    }

    public int clearSession(String session) {
        int removed = 0;
        List<UUID> ids = sessionEntities.remove(session);
        if (ids != null) {
            for (UUID id : ids) {
                Entity entity = Bukkit.getEntity(id);
                if (entity != null && entity.isValid()) {
                    entity.remove();
                    removed++;
                }
            }
        }
        String tag = "pv:" + session;
        for (World world : Bukkit.getWorlds()) {
            for (Entity entity : world.getEntities()) {
                if (entity.getScoreboardTags().contains(tag)) {
                    entity.remove();
                    removed++;
                }
            }
        }
        return removed;
    }

    public int sweepAllOrphans() {
        int removed = 0;
        sessionEntities.clear();
        for (World world : Bukkit.getWorlds()) {
            for (Entity entity : world.getEntities()) {
                Set<String> tags = entity.getScoreboardTags();
                if (tags.contains(GLOBAL_TAG) || tags.stream().anyMatch(t -> t.startsWith("pv:"))) {
                    entity.remove();
                    removed++;
                }
            }
        }
        return removed;
    }
}
