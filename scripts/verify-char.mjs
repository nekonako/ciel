// Verify the character renderer: relay params/expression, imported .livliv
// character, and switching back to plexus. Uses a throwaway data: import so
// we don't touch the project files.
import { spawn } from "node:child_process";
import { createConnection } from "node:net";
import { chromium } from "playwright";
import WebSocket from "ws";

const PORT = 8791;
const server = spawn(process.execPath, ["server/params.mjs"], {
  env: { ...process.env, PORT: String(PORT) },
  stdio: ["ignore", "inherit", "inherit"],
});
await new Promise((r) => setTimeout(r, 600));

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 900, height: 800 } });
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => { if (m.type() === "error") console.log("console:", m.text()); });
await page.goto(`http://127.0.0.1:5173/?relay=ws://127.0.0.1:${PORT}/`, { waitUntil: "networkidle" });
await page.waitForTimeout(800);

const ctrl = new WebSocket(`ws://127.0.0.1:${PORT}/`);
await new Promise((r, j) => { ctrl.on("open", r); ctrl.on("error", j); });

// Import the character through the file input (playwright can set files).
const [chooser] = await Promise.all([
  page.waitForEvent("filechooser"),
  page.evaluate(() => {
    const btns = [...document.querySelectorAll("#mode button")];
    btns[btns.length - 1].click(); // "import..."
  }),
]);
await chooser.setFiles("/tmp/v05.livliv");
await page.waitForTimeout(2500);
const hasPlayer = await page.evaluate(() => window.__livlivLoaded ?? null);
console.log("loaded:", hasPlayer);
await page.screenshot({ path: "/tmp/char-idle.png" });

ctrl.send(JSON.stringify({ expression: "smug" }));
await page.waitForTimeout(900);
await page.screenshot({ path: "/tmp/char-smug.png" });

ctrl.send(JSON.stringify({ params: { mouthOpen: 0.9 } }));
await page.waitForTimeout(600);
await page.screenshot({ path: "/tmp/char-mouth.png" });

// Back to plexus.
const clicked = await page.evaluate(() => {
  const btns = [...document.querySelectorAll("#mode button")];
  btns[0].click();
  return btns.map(b => b.textContent);
});
console.log("mode buttons:", clicked);
ctrl.send(JSON.stringify({ activity: "thinking" }));
await page.waitForTimeout(1200);
await page.screenshot({ path: "/tmp/char-back-plexus.png" });

ctrl.close();
await browser.close();
server.kill();
console.log(errors.length ? "FAIL:\n" + errors.join("\n") : "PASS (no page errors)");
process.exit(errors.length ? 1 : 0);
