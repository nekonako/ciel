import { AvatarRenderer } from "./render";
import { EXPRESSIONS, IDLE_PARAMS, PARAM_NAMES, type Params, type RigJson } from "./rig";
import { LipSync } from "./audio";
import { FaceTracker } from "./face";
import { PlexusRenderer, type ActivityName, type EmotionName } from "./plexus";

async function boot(): Promise<void> {
  const canvas = document.getElementById("stage") as HTMLCanvasElement;
  const res = await fetch("character/rig.json");
  const rig = (await res.json()) as RigJson;
  canvas.width = rig.width;
  canvas.height = rig.height;

  const renderer = new AvatarRenderer(canvas, rig);
  await renderer.load();

  // Alternate renderer: a constellation of drifting nodes driven by the same
  // relay stream (activity presets, emotion tint, lip-sync band).
  const plexus = new PlexusRenderer(canvas);
  let plexusMode = false;
  const modeEl = document.getElementById("mode") as HTMLDivElement;
  const modeBtn = document.createElement("button");
  const syncModeBtn = (): void => {
    modeBtn.textContent = plexusMode ? "plexus" : "anime";
    modeBtn.classList.toggle("active", plexusMode);
  };
  modeBtn.addEventListener("click", () => {
    plexusMode = !plexusMode;
    syncModeBtn();
  });
  modeEl.appendChild(modeBtn);
  syncModeBtn();
  // Debug hook for e2e assertions (read-only view of the plexus state).
  Object.defineProperty(window, "__plexusActivity", {
    get: () => (plexusMode ? plexus.currentActivity : null),
  });

  const paramsEl = document.getElementById("params") as HTMLDivElement;
  const sliders = new Map<string, HTMLInputElement>();
  for (const name of PARAM_NAMES) {
    const row = document.createElement("label");
    row.innerHTML = `<span>${name}</span><input type="range" min="-1" max="1" step="0.01" value="0">`;
    const input = row.querySelector("input") as HTMLInputElement;
    input.addEventListener("input", () => {
      renderer.set({ [name]: parseFloat(input.value) } as Partial<Params>);
    });
    sliders.set(name, input);
    paramsEl.appendChild(row);
  }

  // Expressions replace the whole pose: start from IDLE so stale values
  // (e.g. a mouth pushed open over WS) cannot leak into the next expression.
  function applyExpression(name: string): void {
    const full = { ...IDLE_PARAMS, ...(EXPRESSIONS[name] ?? {}) } as Partial<Params>;
    renderer.set(full);
    for (const [k, v] of Object.entries(full)) {
      const s = sliders.get(k);
      if (s) s.value = String(v);
    }
    // Emotion also tints the plexus accent (activity presets stay in charge).
    plexus.setEmotion(name as EmotionName);
  }

  // Sensors: webcam face tracking and mic lip-sync, both opt-in toggles.
  const lip = new LipSync();
  const face = new FaceTracker();
  const sensorEl = document.getElementById("sensors") as HTMLDivElement;
  const statusEl = document.createElement("span");
  statusEl.className = "sensor-status";
  statusEl.textContent = "offline";
  const camBtn = document.createElement("button");
  camBtn.textContent = "camera";
  const micBtn = document.createElement("button");
  micBtn.textContent = "mic";
  sensorEl.append(camBtn, micBtn, statusEl);

  camBtn.addEventListener("click", () => {
    void (async () => {
      if (face.enabled) {
        face.disable();
        camBtn.classList.remove("active");
        statusEl.textContent = lip.mouth() !== null || micBtn.classList.contains("active") ? "mic" : "offline";
        return;
      }
      statusEl.textContent = "starting camera...";
      try {
        await face.enable();
        camBtn.classList.add("active");
        statusEl.textContent = "tracking";
      } catch {
        statusEl.textContent = "camera unavailable";
      }
    })();
  });

  micBtn.addEventListener("click", () => {
    void (async () => {
      if (micBtn.classList.contains("active")) {
        lip.disableMic();
        micBtn.classList.remove("active");
        statusEl.textContent = face.enabled ? "tracking" : "offline";
        return;
      }
      statusEl.textContent = "starting mic...";
      try {
        await lip.enableMic();
        micBtn.classList.add("active");
        statusEl.textContent = "listening";
      } catch {
        statusEl.textContent = "mic unavailable";
      }
    })();
  });

  const exprEl = document.getElementById("expressions") as HTMLDivElement;
  for (const name of Object.keys(EXPRESSIONS)) {
    const b = document.createElement("button");
    b.textContent = name;
    b.addEventListener("click", () => applyExpression(name));
    exprEl.appendChild(b);
  }

  let last = performance.now();
  function loop(now: number): void {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const mouth = lip.mouth();
    if (plexusMode) {
      // Plexus: the mouth envelope swells the lower speaking band; face
      // tracking does not apply to the constellation.
      plexus.setMouth(mouth ?? 0);
      plexus.tick(dt);
      plexus.render();
    } else {
      // Sensor overrides sit on top of whatever expression/params are set:
      // face tracking drives the whole pose, audio drives only the mouth.
      const faceParams = face.tick(now);
      if (faceParams) renderer.set(faceParams);
      if (mouth !== null) renderer.set({ mouthOpen: mouth });
      renderer.tick(dt);
      renderer.render();
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  const wsProto = location.protocol === "https:" ? "wss" : "ws";
  // Same-origin path proxied to the relay (vite dev proxy / reverse proxy);
  // fall back to the direct relay port when no proxy is in front.
  // `?relay=<wss-url>` overrides the endpoint (e.g. page served by one tunnel,
  // relay reached through another that supports WebSocket upgrades).
  const relayOverride = new URLSearchParams(location.search).get("relay");
  // Some embedders load the page in an opaque-origin wrapper (srcdoc) where
  // location.host is empty; in that case we cannot derive the relay host and
  // the page simply runs in local-only mode until ?relay= is provided.
  const host = location.host || (document.baseURI ? new URL(document.baseURI).host : "");
  const wsUrl = relayOverride
    ? relayOverride
    : location.port === "8790"
      ? `${wsProto}://${host}/?role=page`
      : `${wsProto}://${host}/relay/?role=page`;
  const ws = host ? new WebSocket(wsUrl) : null;
  if (ws) {
    ws.addEventListener("message", (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as {
          params?: Partial<Params>;
          expression?: string;
          activity?: string;
          tts?: { data: string };
        };
        if (msg.activity) {
          plexus.setActivity(msg.activity as ActivityName);
        }
        if (msg.params) {
          renderer.set(msg.params);
          for (const [k, v] of Object.entries(msg.params)) {
            const s = sliders.get(k);
            if (s) s.value = String(v);
          }
        }
        if (msg.expression && EXPRESSIONS[msg.expression]) {
          applyExpression(msg.expression);
        }
        if (msg.tts && typeof msg.tts.data === "string") {
          void lip.playWav(msg.tts.data);
        }
      } catch { /* ignore malformed */ }
    });
  }
}

boot();
