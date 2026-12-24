// Param relay: pages (avatar) connect and receive; controllers (ciel bridge,
// test scripts) connect and push {params?, expression?} state; any client can
// also publish {"event": {...}} transcript entries (voice daemon, CLI, page).
// Every push is broadcast to all pages. The last state push and the recent
// event ring are replayed to newly connected pages.
import { WebSocketServer } from "ws";

const PORT = Number(process.env.PORT ?? 8790);
const wss = new WebSocketServer({ port: PORT });

/** @type {Set<import("ws").WebSocket>} */
const pages = new Set();
// Last controller *state* push (params/expression/activity/tts), replayed to
// pages that connect later so a late-joining page renders the current state.
let lastState = null;

// Transcript ring: recent {"event": {...}} messages from every channel,
// replayed to pages that connect later so the chat panel shows the recent
// conversation instead of an empty log.
const recentEvents = [];
const MAX_EVENTS = 100;

function pushEvent(ev) {
  recentEvents.push(ev);
  if (recentEvents.length > MAX_EVENTS) recentEvents.shift();
}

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
    if (msg && typeof msg === "object" && msg.event) {
      // Transcript event: record for late joiners and forward to pages; keep
      // it out of the state replay (an event is not avatar state).
      pushEvent(msg.event);
    } else if (role === "controller") {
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
    // Replay the recent transcript first, then the current avatar state.
    for (const ev of recentEvents) {
      ws.send(JSON.stringify({ event: ev }));
    }
    if (lastState) ws.send(JSON.stringify(lastState));
  }
});

console.log(`[params] listening on ws://0.0.0.0:${PORT}`);
