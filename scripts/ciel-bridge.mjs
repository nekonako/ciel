// ciel <-> avatar bridge: reads user text from stdin, asks the LLM (any
// OpenAI-compatible endpoint), forwards the [emotion] tag as {expression} and
// the spoken reply as {tts} wav over the params WebSocket. TTS uses
// ciel-voice when a voice model is installed, else a synth fallback.
//
// Lifecycle events ({activity}) let renderers like the plexus avatar show
// what the agent is doing: thinking -> writing -> speaking -> neutral,
// or error when the LLM call fails.
//
//   LLM_API_KEY=... node scripts/ciel-bridge.mjs [--url URL] [--model M] [--ws WS]

import { createInterface } from "node:readline";
import { existsSync, readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { WebSocket } from "ws";
import { synthSpeech, wavDurationSec } from "./wavsynth.mjs";

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf("--" + name);
  return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};
const URL_ = opt("url", process.env.LLM_URL ?? "http://127.0.0.1:56827/v1/chat/completions");
const KEY = opt("key", process.env.LLM_API_KEY ?? "");
const WS_URL = opt("ws", "ws://127.0.0.1:8790/");
const MODEL = opt("model", process.env.LLM_MODEL ?? "local");
const CIEL_VOICE = opt("voice", process.env.CIEL_VOICE ?? "/home/nekonako/dev/ciel/target/release/ciel-voice");
const EMOTIONS = ["neutral", "joy", "sad", "angry", "surprised", "smug", "shy"];
const SYSTEM =
  "You are a VTuber companion chatting live. Start every reply with exactly one tag from: " +
  EMOTIONS.map((e) => `[${e}]`).join(" ") +
  ". Reply in at most two short sentences.";

const ws = new WebSocket(WS_URL);
ws.on("open", () => console.error("[bridge] connected to avatar page relay"));
ws.on("close", () => process.exit(0));

function tts(text) {
  const out = "/tmp/ciel-bridge-tts.wav";
  if (existsSync(CIEL_VOICE)) {
    const r = spawnSync(CIEL_VOICE, ["say", "--out", out, text], { encoding: "utf8" });
    if (r.status === 0 && existsSync(out)) return readFileSync(out);
    console.error("[bridge] ciel-voice failed, using synth fallback");
  }
  return synthSpeech(text);
}

async function askLLM(userText) {
  const headers = { "Content-Type": "application/json" };
  if (KEY) headers.Authorization = `Bearer ${KEY}`;
  const res = await fetch(URL_, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: MODEL,
      messages: [
        { role: "system", content: SYSTEM },
        { role: "user", content: userText },
      ],
      max_tokens: 120,
      temperature: 0.8,
    }),
  });
  if (!res.ok) throw new Error(`LLM ${res.status}: ${await res.text()}`);
  const j = await res.json();
  return (j.choices?.[0]?.message?.content ?? "").trim();
}

const rl = createInterface({ input: process.stdin });
rl.on("line", async (line) => {
  const text = line.trim();
  if (!text) return;
  try {
    ws.send(JSON.stringify({ activity: "thinking" }));
    const reply = await askLLM(text);
    ws.send(JSON.stringify({ activity: "writing" }));
    const m = reply.match(/^\[(neutral|joy|sad|angry|surprised|smug|shy)\]/);
    const expression = m ? m[1] : "neutral";
    const speech = m ? reply.slice(m[0].length).trim() : reply;
    console.error(`[bridge] ${expression}: ${speech}`);
    if (!speech) {
      ws.send(JSON.stringify({ activity: "neutral" }));
      return;
    }
    ws.send(JSON.stringify({ expression }));
    const wav = tts(speech);
    ws.send(JSON.stringify({ activity: "speaking", tts: { data: wav.toString("base64") } }));
    // Keep the relay busy-free: next line may arrive whenever the user types.
    console.error(`[bridge] tts ${wavDurationSec(wav).toFixed(2)}s sent`);
    // Return to neutral once the sentence is done playing.
    const waitMs = (wavDurationSec(wav) + 0.4) * 1000;
    setTimeout(() => ws.send(JSON.stringify({ activity: "neutral" })), waitMs);
  } catch (err) {
    console.error("[bridge] error:", err.message);
    ws.send(JSON.stringify({ activity: "error" }));
    setTimeout(() => ws.send(JSON.stringify({ activity: "neutral" })), 2500);
  }
});
