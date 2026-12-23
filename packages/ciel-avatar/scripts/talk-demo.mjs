// Offline talk demo: plays a scripted conversation (expression + synth voice)
// over the WS relay so the "talking avatar" loop can be seen without an LLM.
import { WebSocket } from "ws";
import { synthSpeech, wavDurationSec } from "./wavsynth.mjs";

const SCRIPT = [
  { expression: "joy", say: "Hi there! Nice to meet you." },
  { expression: "surprised", say: "Oh really? That is amazing!" },
  { expression: "smug", say: "Of course I am amazing." },
  { expression: "shy", say: "Ah, stop it, you are making me blush." },
  { expression: "sad", say: "Though I do get a little sad sometimes." },
  { expression: "joy", say: "Anyway, let us talk about something fun!" },
];

const ws = new WebSocket("ws://127.0.0.1:8790/");
await new Promise((r, j) => { ws.on("open", r); ws.on("error", j); });
console.log("[demo] connected; playing scripted conversation");

for (const step of SCRIPT) {
  ws.send(JSON.stringify({ expression: step.expression }));
  const wav = synthSpeech(step.say);
  ws.send(JSON.stringify({ activity: "speaking", tts: { data: wav.toString("base64") } }));
  const waitMs = (wavDurationSec(wav) + 0.5) * 1000;
  await new Promise((r) => setTimeout(r, waitMs));
}
ws.send(JSON.stringify({ activity: "neutral" }));
ws.close();
process.exit(0);
