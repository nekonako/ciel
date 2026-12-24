// Chat-panel + cross-channel e2e against a RUNNING assistant stack
// (page :5173, relay :8790, server :8080 — see scripts/assistant.sh).
// Verifies the unified-assistant surface:
//   1. a transcript from another channel (CLI) arrives over the relay and
//      renders in the page's chat log with its channel badge,
//   2. typing in the page streams a reply back into the same log,
//   3. both turns accumulate in the shared server session ("ciel").
// Run from the repo root: node packages/ciel-avatar/scripts/chat-e2e.mjs
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const PAGE = process.env.CIEL_CHAT_PAGE ?? "http://127.0.0.1:5173/";
const SERVER = process.env.CIEL_CHAT_SERVER ?? "http://127.0.0.1:8080";
const SESSION = process.env.CIEL_CHAT_SESSION ?? "ciel";
const SHOT = process.env.CIEL_CHAT_SHOT ?? "run/assistant/chat-panel.png";
const CLI = fileURLToPath(new URL("../../../target/release/ciel", import.meta.url));

const errors = [];
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1000, height: 800 } });
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => {
  if (m.type() === "error") errors.push("console: " + m.text());
});

await page.goto(PAGE, { waitUntil: "networkidle" });
await page.waitForSelector("#chat-input", { timeout: 15_000 });
console.log("[chat-e2e] page loaded, chat panel present");

// 1) Cross-channel: a CLI turn must show up on the page via the relay.
const cliNeedle = `relay-crosscheck-${Date.now()}`;
execFileSync(
  CLI,
  ["-u", SERVER, "chat", `Reply with exactly: ${cliNeedle}`, "--session", SESSION, "--no-stream"],
  { stdio: "pipe" }
);
await page.waitForFunction(
  (needle) =>
    [...document.querySelectorAll("#chat-log .chat-line")].some(
      (l) =>
        l.querySelector(".chat-chan")?.textContent !== "page" &&
        l.textContent.toLowerCase().includes(needle.toLowerCase())
    ),
  cliNeedle,
  { timeout: 60_000 }
);
console.log("[chat-e2e] CLI transcript rendered on the page via relay");

// 2) Typed turn: page input -> streamed assistant reply.
await page.fill("#chat-input", "Say exactly: BANANA42. Nothing else.");
await page.press("#chat-input", "Enter");
await page.waitForFunction(
  () =>
    [...document.querySelectorAll("#chat-log .chat-line.chat-assistant")].some((l) =>
      l.textContent.toLowerCase().includes("banana42")
    ),
  null,
  { timeout: 180_000 }
);
const logText = await page.textContent("#chat-log");
if (/error:|\(empty reply\)/.test(logText)) {
  throw new Error("chat log contains an error/empty marker: " + logText.slice(-400));
}
console.log("[chat-e2e] typed turn streamed back on the page");

// 3) Shared session: both surfaces' turns persisted server-side.
const hist = await (await fetch(`${SERVER}/api/sessions/${SESSION}`)).json();
const all = JSON.stringify(hist);
if (!all.includes(cliNeedle) || !all.toLowerCase().includes("banana42")) {
  throw new Error(`shared session "${SESSION}" is missing one of the turns`);
}
console.log("[chat-e2e] shared session contains turns from CLI and page");

await page.screenshot({ path: SHOT });
console.log("[chat-e2e] screenshot:", SHOT);
if (errors.length) {
  console.error("[chat-e2e] page errors:\n" + errors.join("\n"));
  await browser.close();
  process.exit(1);
}
await browser.close();
console.log("[chat-e2e] PASS");
