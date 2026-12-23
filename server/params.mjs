// Param relay: pages (avatar) connect and receive; controllers (ciel bridge,
// test scripts) connect and push {params?, expression?}; every push is
// broadcast to all pages. Last push is replayed to newly connected pages.
import { WebSocketServer } from "ws";

const PORT = Number(process.env.PORT ?? 8790);
const wss = new WebSocketServer({ port: PORT });

/** @type {Set<import("ws").WebSocket>} */
const pages = new Set();
let lastState = null;

wss.on("connection", (ws, req) => {
  const role = req.url?.includes("role=page") ? "page" : "controller";
  console.log(`[params] ${role} connected (${wss.clients.size} total)`);
  ws.on("message", (data) => {
    let msg;
    try {
      msg = JSON.parse(String(data));
    } catch {
      return; // ignore malformed
    }
    if (role === "controller") {
      lastState = msg;
      const preview = JSON.stringify(msg, (k, v) =>
        typeof v === "string" && v.length > 48 ? `${v.slice(0, 48)}…(${v.length} bytes)` : v,
      );
      console.log("[params] relay:", preview);
    }
    for (const client of pages) {
      if (client !== ws && client.readyState === client.OPEN) client.send(String(data));
    }
  });
  ws.on("close", () => {
    pages.delete(ws);
    console.log(`[params] ${role} disconnected (${wss.clients.size} total)`);
  });
  if (role === "page") {
    pages.add(ws);
    if (lastState) ws.send(JSON.stringify(lastState));
  }
});

console.log(`[params] listening on ws://0.0.0.0:${PORT}`);
