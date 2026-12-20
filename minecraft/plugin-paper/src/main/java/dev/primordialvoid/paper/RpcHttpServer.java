package dev.primordialvoid.paper;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.plugin.java.JavaPlugin;
import org.joml.Vector3f;

/**
 * Localhost-only (127.0.0.1) JSON-RPC 2.0 server for the Paper plugin.
 *
 * Uses JDK HttpServer + Paper's bundled Gson — zero extra shaded JARs.
 */
public final class RpcHttpServer {
    private static final Gson GSON = new Gson();
    private final JavaPlugin plugin;
    private final DisplayOverlayRenderer displayRenderer;
    private final EventEmitterListener eventListener;
    private final int port;
    private HttpServer server;

    public RpcHttpServer(
        JavaPlugin plugin,
        DisplayOverlayRenderer displayRenderer,
        EventEmitterListener eventListener,
        int port
    ) {
        this.plugin = plugin;
        this.displayRenderer = displayRenderer;
        this.eventListener = eventListener;
        this.port = port;
    }

    public void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 0);
        server.createContext("/health", this::handleHealth);
        server.createContext("/rpc", this::handleRpc);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.start();
    }

    public void stop() {
        if (server != null) {
            server.stop(0);
            server = null;
        }
    }

    private void handleHealth(HttpExchange exchange) throws IOException {
        sendJson(exchange, 200, Map.of(
            "ok", true,
            "plugin", "PrimordialVoid",
            "api", "26.3",
            "host", "127.0.0.1",
            "port", port
        ));
    }

    private void handleRpc(HttpExchange exchange) throws IOException {
        if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
            sendJson(exchange, 405, Map.of("error", "POST required"));
            return;
        }
        String body;
        try (InputStream is = exchange.getRequestBody()) {
            body = new String(is.readAllBytes(), StandardCharsets.UTF_8);
        }
        JsonObject req;
        try {
            req = JsonParser.parseString(body).getAsJsonObject();
        } catch (Exception e) {
            sendJson(exchange, 400, rpcError(null, -32700, "Invalid JSON"));
            return;
        }

        JsonElement idEl = req.get("id");
        String method = req.has("method") ? req.get("method").getAsString() : "";
        JsonObject params = req.has("params") && req.get("params").isJsonObject()
            ? req.getAsJsonObject("params")
            : new JsonObject();

        try {
            Object result = dispatch(method, params);
            sendJson(exchange, 200, rpcOk(idEl, result));
        } catch (Exception e) {
            sendJson(exchange, 500, rpcError(idEl, -32000, String.valueOf(e.getMessage())));
        }
    }

    private Object dispatch(String method, JsonObject params) throws Exception {
        return switch (method) {
            case "episode.reset" -> handleEpisodeReset(params);
            case "episode.step" -> handleEpisodeStep();
            case "overlay.show" -> handleOverlayShow(params);
            case "overlay.clear" -> handleOverlayClear(params);
            default -> throw new IllegalArgumentException("Unknown RPC method: " + method);
        };
    }

    private Map<String, Object> handleEpisodeReset(JsonObject params) throws Exception {
        boolean clearOverlays = !params.has("clear_overlays") || params.get("clear_overlays").getAsBoolean();
        boolean freeze = !params.has("freeze_environment") || params.get("freeze_environment").getAsBoolean();

        return runOnMain(() -> {
            if (clearOverlays) {
                displayRenderer.sweepAllOrphans();
            }
            World world = Bukkit.getWorlds().getFirst();
            if (freeze) {
                WorldResetManager.freezeEnvironment(world);
            }
            eventListener.drain();
            Location spawn = world.getSpawnLocation();
            Player player = Bukkit.getOnlinePlayers().stream().findFirst().orElse(null);
            Location pos = player != null ? player.getLocation() : spawn;
            List<Double> posList = List.of(pos.getX(), pos.getY(), pos.getZ());
            return Map.of(
                "spawn_pos", posList,
                "world", world.getName(),
                "observation", Map.of("pos", posList)
            );
        });
    }

    private Map<String, Object> handleEpisodeStep() throws Exception {
        return runOnMain(() -> {
            List<EventEmitterListener.ServerEvent> rawEvents = eventListener.drain();
            List<Map<String, Object>> events = rawEvents.stream()
                .map(ev -> Map.<String, Object>of(
                    "kind", ev.kind(),
                    "pos", List.of(ev.x(), ev.y(), ev.z()),
                    "data", ev.data()
                ))
                .toList();

            Player player = Bukkit.getOnlinePlayers().stream().findFirst().orElse(null);
            Location loc = player != null ? player.getLocation() : Bukkit.getWorlds().getFirst().getSpawnLocation();
            List<Double> posList = List.of(loc.getX(), loc.getY(), loc.getZ());

            Map<String, Integer> inventory = new HashMap<>();
            if (player != null) {
                for (ItemStack item : player.getInventory().getContents()) {
                    if (item != null && !item.getType().isAir()) {
                        inventory.merge(item.getType().name(), item.getAmount(), Integer::sum);
                    }
                }
            }

            return Map.of(
                "player_pos", posList,
                "events", events,
                "terminated", false,
                "truncated", false,
                "task_reward", 0.0,
                "state", Map.of("pos", posList, "inventory", inventory),
                "observation", Map.of("pos", posList, "inventory", inventory)
            );
        });
    }

    private Map<String, Object> handleOverlayShow(JsonObject params) throws Exception {
        String session = params.has("session") ? params.get("session").getAsString() : "default";
        JsonArray primitives = params.has("primitives") && params.get("primitives").isJsonArray()
            ? params.getAsJsonArray("primitives")
            : new JsonArray();

        return runOnMain(() -> {
            World world = Bukkit.getWorlds().getFirst();
            displayRenderer.clearSession(session);
            int spawned = 0;

            for (JsonElement el : primitives) {
                if (!el.isJsonObject()) continue;
                JsonObject obj = el.getAsJsonObject();
                String kind = obj.has("kind") ? obj.get("kind").getAsString() : "";
                String role = obj.has("role") ? obj.get("role").getAsString() : "agent_path";
                if (!displayRenderer.isRoleVisible(role)) continue;

                switch (kind) {
                    case "polyline" -> {
                        if (!obj.has("points") || !obj.get("points").isJsonArray()) break;
                        JsonArray pts = obj.getAsJsonArray("points");
                        for (int i = 0; i < pts.size() - 1; i++) {
                            Vector3f p1 = parseVec3(pts.get(i).getAsJsonObject());
                            Vector3f p2 = parseVec3(pts.get(i + 1).getAsJsonObject());
                            displayRenderer.spawnLine(world, session, role, p1, p2);
                            spawned++;
                        }
                    }
                    case "box" -> {
                        Vector3f min = parseVec3(obj.getAsJsonObject("min"));
                        Vector3f max = parseVec3(obj.getAsJsonObject("max"));
                        displayRenderer.spawnBox(world, session, role, min, max);
                        spawned++;
                    }
                    case "marker" -> {
                        Vector3f pos = parseVec3(obj.getAsJsonObject("pos"));
                        float r = OverlayPalette.get(role).thickness();
                        displayRenderer.spawnBox(
                            world,
                            session,
                            role,
                            new Vector3f(pos.x - r, pos.y - r, pos.z - r),
                            new Vector3f(pos.x + r, pos.y + r, pos.z + r)
                        );
                        spawned++;
                    }
                    default -> {
                        // Ignore unknown primitive kinds cleanly
                    }
                }
            }
            return Map.of("rendered", spawned, "session", session);
        });
    }

    private Map<String, Object> handleOverlayClear(JsonObject params) throws Exception {
        String session = params.has("session") ? params.get("session").getAsString() : null;
        return runOnMain(() -> {
            int removed = session != null && !session.isBlank()
                ? displayRenderer.clearSession(session)
                : displayRenderer.sweepAllOrphans();
            return Map.of("cleared", true, "removed", removed);
        });
    }

    private static Vector3f parseVec3(JsonObject obj) {
        return new Vector3f(
            obj.get("x").getAsFloat(),
            obj.get("y").getAsFloat(),
            obj.get("z").getAsFloat()
        );
    }

    private <T> T runOnMain(java.util.concurrent.Callable<T> task) throws Exception {
        if (Bukkit.isPrimaryThread()) {
            return task.call();
        }
        CompletableFuture<T> future = new CompletableFuture<>();
        Bukkit.getScheduler().runTask(plugin, () -> {
            try {
                future.complete(task.call());
            } catch (Exception e) {
                future.completeExceptionally(e);
            }
        });
        return future.get(10, TimeUnit.SECONDS);
    }

    private static Map<String, Object> rpcOk(JsonElement id, Object result) {
        Map<String, Object> resp = new HashMap<>();
        resp.put("jsonrpc", "2.0");
        resp.put("id", id);
        resp.put("result", result);
        return resp;
    }

    private static Map<String, Object> rpcError(JsonElement id, int code, String message) {
        Map<String, Object> resp = new HashMap<>();
        resp.put("jsonrpc", "2.0");
        resp.put("id", id);
        resp.put("error", Map.of("code", code, "message", message));
        return resp;
    }

    private static void sendJson(HttpExchange exchange, int status, Object payload) throws IOException {
        byte[] bytes = GSON.toJson(payload).getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = exchange.getResponseBody()) {
            os.write(bytes);
        }
    }
}
