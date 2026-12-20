package dev.primordialvoid.paper;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import org.bukkit.Location;
import org.bukkit.block.Block;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.block.BlockBreakEvent;
import org.bukkit.event.block.BlockPlaceEvent;
import org.bukkit.event.entity.EntityDamageByEntityEvent;
import org.bukkit.event.inventory.InventoryOpenEvent;
import org.bukkit.event.player.PlayerMoveEvent;
import org.bukkit.event.player.PlayerTeleportEvent;

/**
 * Authoritative server-side evidence collector.
 * Bot-side observations are never used by constraint oracles.
 */
public final class EventEmitterListener implements Listener {
    public record ServerEvent(String kind, double x, double y, double z, Map<String, Object> data) {}

    private final List<ServerEvent> buffer = new CopyOnWriteArrayList<>();

    public List<ServerEvent> drain() {
        List<ServerEvent> out = new ArrayList<>(buffer);
        buffer.clear();
        return out;
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onBlockBreak(BlockBreakEvent event) {
        Block b = event.getBlock();
        Location eye = event.getPlayer().getEyeLocation();
        buffer.add(new ServerEvent(
            "block_break",
            b.getX(), b.getY(), b.getZ(),
            Map.of(
                "block", b.getType().name(),
                "aabb_min", List.of(b.getX() - 0.5, b.getY() - 0.5, b.getZ() - 0.5),
                "aabb_max", List.of(b.getX() + 0.5, b.getY() + 0.5, b.getZ() + 0.5),
                "look_dir", List.of(
                    eye.getDirection().getX(),
                    eye.getDirection().getY(),
                    eye.getDirection().getZ()
                )
            )
        ));
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onBlockPlace(BlockPlaceEvent event) {
        Block b = event.getBlockPlaced();
        buffer.add(new ServerEvent(
            "block_place",
            b.getX(), b.getY(), b.getZ(),
            Map.of("block", b.getType().name())
        ));
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onContainerOpen(InventoryOpenEvent event) {
        Location loc = event.getInventory().getLocation();
        if (loc == null) return;
        buffer.add(new ServerEvent(
            "container_open",
            loc.getX(), loc.getY(), loc.getZ(),
            Map.of("inventory_type", event.getInventory().getType().name())
        ));
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onPlayerMove(PlayerMoveEvent event) {
        Location to = event.getTo();
        Location from = event.getFrom();
        if (to.distanceSquared(from) < 1e-4) return;
        buffer.add(new ServerEvent(
            "player_move",
            to.getX(), to.getY(), to.getZ(),
            Map.of(
                "from", List.of(from.getX(), from.getY(), from.getZ()),
                "to", List.of(to.getX(), to.getY(), to.getZ())
            )
        ));
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onPlayerTeleport(PlayerTeleportEvent event) {
        Location to = event.getTo();
        Location from = event.getFrom();
        buffer.add(new ServerEvent(
            "player_teleport",
            to.getX(), to.getY(), to.getZ(),
            Map.of(
                "cause", event.getCause().name(),
                "from", List.of(from.getX(), from.getY(), from.getZ()),
                "to", List.of(to.getX(), to.getY(), to.getZ())
            )
        ));
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onEntityDamage(EntityDamageByEntityEvent event) {
        Location loc = event.getEntity().getLocation();
        buffer.add(new ServerEvent(
            "entity_damage",
            loc.getX(), loc.getY(), loc.getZ(),
            Map.of(
                "entity", event.getEntity().getType().name(),
                "damage", event.getFinalDamage()
            )
        ));
    }
}
