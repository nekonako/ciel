// Minimal static server for dist/ with a same-origin WebSocket relay proxy.
// Used to serve the production build behind tunnels/reverse proxies where the
// vite dev server's per-module requests would be too slow.
import { createServer } from "node:http";
import { createConnection } from "node:net";
import { gzipSync } from "node:zlib";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(fileURLToPath(new URL(".", import.meta.url)), "..", "dist");
const PORT = Number(process.env.PORT ?? 5174);
const RELAY_HOST = process.env.RELAY_HOST ?? "127.0.0.1";
const RELAY_PORT = Number(process.env.RELAY_PORT ?? 8790);
const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".wasm": "application/wasm", ".png": "image/png",
  ".svg": "image/svg+xml", ".wav": "audio/wav", ".mp3": "audio/mpeg",
};

const GZIPPABLE = /^(text\/javascript|text\/css|application\/json|text\/html|image\/svg\+xml|application\/wasm)$/;
const send = (res, code, type, data, req) => {
  if (!data) {
    res.writeHead(code, {});
    return res.end();
  }
  const headers = { "content-type": type, "cache-control": "no-cache", vary: "accept-encoding" };
  // Gzip text-ish assets: free tunnels are bandwidth-starved, 42 kB beats 135 kB.
  if (code === 200 && GZIPPABLE.test(type) && (req?.headers["accept-encoding"] ?? "").includes("gzip")) {
    res.writeHead(code, { ...headers, "content-encoding": "gzip" });
    return res.end(gzipSync(data));
  }
  res.writeHead(code, headers);
  res.end(data);
};

const server = createServer(async (req, res) => {
  if (req.url.startsWith("/relay")) return send(res, 400, "text/plain", "relay requires a WebSocket upgrade");
  let path = normalize(decodeURIComponent(req.url.split("?")[0]));
  if (path === "/") path = "/index.html";
  const file = join(ROOT, path);
  if (!file.startsWith(ROOT)) return send(res, 403, "text/plain", "forbidden");
  try {
    const data = await readFile(file);
    send(res, 200, MIME[extname(file)] ?? "application/octet-stream", data, req);
  } catch {
    try {
      send(res, 200, "text/html", await readFile(join(ROOT, "index.html")));
    } catch {
      send(res, 404, "text/plain", "not found");
    }
  }
});

// Forward WebSocket upgrades to the local params relay, verbatim.
server.on("upgrade", (req, socket) => {
  const upstream = createConnection(RELAY_PORT, RELAY_HOST);
  upstream.on("connect", () => {
    let raw = `${req.method} ${req.url} HTTP/1.1\r\n`;
    for (let i = 0; i < req.rawHeaders.length; i += 2) raw += `${req.rawHeaders[i]}: ${req.rawHeaders[i + 1]}\r\n`;
    upstream.write(`${raw}\r\n`);
    upstream.pipe(socket);
    socket.pipe(upstream);
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
});

server.listen(PORT, () => console.log(`[serve-dist] http://0.0.0.0:${PORT} (relay proxy -> :${RELAY_PORT})`));
