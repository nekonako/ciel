// End-to-end check: spawn the param server, open the avatar page headless,
// push parameters + an expression over WS, screenshot the result.
import { spawn } from "node:child_process";
import { chromium } from "playwright";
import WebSocket from "ws";
import { synthSpeech } from "./wavsynth.mjs";

const PORT = 8790;
const server = spawn(process.execPath, ["server/params.mjs"], {
  env: { ...process.env, PORT: String(PORT) },
  stdio: ["ignore", "inherit", "inherit"],
});
await new Promise((r) => setTimeout(r, 600));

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

ctrl.close();
await browser.close();
server.kill();

const ok = errors.length === 0;
console.log(ok ? "E2E PASS (no page errors)" : "E2E FAIL:\n" + errors.join("\n"));
process.exit(ok ? 0 : 1);
