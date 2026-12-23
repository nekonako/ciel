import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  build: { target: "es2022" },
  server: {
    // Same-origin relay path so a single tunnel/origin can carry page + WS.
    proxy: {
      "/relay": { target: "http://localhost:8790", ws: true },
    },
    // Dev server may be reached through tunnels/reverse proxies (host check on).
    allowedHosts: true,
    // Send CORS headers so the page works when embedded in an opaque-origin
    // wrapper (e.g. sandboxed preview panes that load pages via srcdoc).
    cors: true,
  },
});
