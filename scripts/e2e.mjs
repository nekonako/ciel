// End-to-end check: spawn the param server, open the avatar page headless,
// push parameters + an expression over WS, screenshot the result, then flip
// to plexus mode and push activity events (thinking/using_tool/debugging/error).
import { spawn } from "node:child_process";
import { createConnection } from "node:net";
import { chromium } from "playwright";
import WebSocket from "ws";
import { synthSpeech } from "./wavsynth.mjs";

const PORT = 8790;
// Reuse a relay that is already listening (e.g. the live one on this host)
// instead of failing on EADDRINUSE; only spawn our own when the port is free.
const portInUse = await new Promise((res) => {
  const s = createConnection({ port: PORT }, () => { s.destroy(); res(true); });
  s.on("error", () => res(false));
});
let server = null;
if (portInUse) {
  console.log(`[e2e] relay already on :${PORT}, reusing it`);
} else {
  server = spawn(process.execPath, ["server/params.mjs"], {
    env: { ...process.env, PORT: String(PORT) },
    stdio: ["ignore", "inherit", "inherit"],
  });
  await new Promise((r) => setTimeout(r, 600));
}

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 900, height: 800 } });
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
await page.goto(`http://127.0.0.1:5173/`, { waitUntil: "networkidle" });
await page.waitForTimeout(1200);

const ctrl = new WebSocket(`ws://127.0.0.1:${PORT}/`);
await new Promise((r, j) => { ctrl.on("open", r); ctrl.on("error", j); });

await page.screenshot({ path: "/tmp/e2e-idle.png" });
ctrl.send(JSON.stringify({ params: { mouthOpen: 0.95, browRaise: 0.5, eyeWide: 0.4, headRoll: 0.15 } }));
await page.waitForTimeout(900);
await page.screenshot({ path: "/tmp/e2e-params.png" });

ctrl.send(JSON.stringify({ expression: "joy" }));
await page.waitForTimeout(900);
await page.screenshot({ path: "/tmp/e2e-joy.png" });

const wav = synthSpeech("Hello everyone, this is a lip sync test of the avatar talking.");
ctrl.send(JSON.stringify({ tts: { data: wav.toString("base64") } }));
await page.waitForTimeout(800);
await page.screenshot({ path: "/tmp/e2e-tts.png" });

// --- plexus mode -----------------------------------------------------------
await page.click("#mode button"); // anime -> plexus
await page.waitForTimeout(400);
ctrl.send(JSON.stringify({ activity: "thinking" }));
await page.waitForTimeout(1500);
await page.screenshot({ path: "/tmp/plexus-thinking.png" });
ctrl.send(JSON.stringify({ activity: "using_tool" }));
await page.waitForTimeout(1800);
await page.screenshot({ path: "/tmp/plexus-using-tool.png" });
ctrl.send(JSON.stringify({ activity: "debugging" }));
await page.waitForTimeout(1800);
await page.screenshot({ path: "/tmp/plexus-debugging.png" });
ctrl.send(JSON.stringify({ activity: "error" }));
await page.waitForTimeout(500);
await page.screenshot({ path: "/tmp/plexus-error.png" });
// Emotion tint + lip-sync band on top of plexus.
ctrl.send(JSON.stringify({ expression: "joy" }));
ctrl.send(JSON.stringify({ activity: "speaking", tts: { data: wav.toString("base64") } }));
await page.waitForTimeout(700);
await page.screenshot({ path: "/tmp/plexus-speaking.png" });
// Staleness: after the 10s timeout the swarm must settle back to neutral.
ctrl.send(JSON.stringify({ expression: "neutral" }));
await page.waitForTimeout(11000);
const settled = await page.evaluate(() => window.__plexusActivity ?? null);
if (settled !== null && settled !== "neutral") {
  errors.push(`plexus did not settle to neutral (activity=${settled})`);
}
await page.screenshot({ path: "/tmp/plexus-neutral.png" });

ctrl.close();
await browser.close();
server?.kill();

const ok = errors.length === 0;
console.log(ok ? "E2E PASS (no page errors)" : "E2E FAIL:\n" + errors.join("\n"));
process.exit(ok ? 0 : 1);
