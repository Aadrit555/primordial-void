/**
 * Localhost-only JSON-RPC 2.0 validation helpers for the mineflayer bridge.
 */
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);

export function assertLoopbackHost(host) {
  if (!LOOPBACK_HOSTS.has(String(host).toLowerCase())) {
    throw new Error(`Refusing non-loopback Minecraft host: ${host}. Sandbox requires 127.0.0.1.`);
  }
}

export function rpcOk(id, result) {
  return JSON.stringify({ jsonrpc: "2.0", id, result });
}

export function rpcErr(id, code, message) {
  return JSON.stringify({ jsonrpc: "2.0", id, error: { code, message } });
}
