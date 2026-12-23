import { Player } from "@livliv-dev/player";
import { LipSync } from "./audio";
import { FaceTracker } from "./face";
import { PlexusRenderer, type ActivityName, type EmotionName } from "./plexus";
import { EMOTION_TO_EXPRESSION } from "./expressions";

async function boot(): Promise<void> {
  const canvas = document.getElementById("stage") as HTMLCanvasElement;
  const wrap = document.getElementById("stage-wrap") as HTMLDivElement;

  // Renderer 1: plexus constellation (default) — activity presets, emotion
  // tint, lip-sync band, no character asset needed.
  const plexus = new PlexusRenderer(canvas);

  // Renderer 2: LivLiv player for imported characters (.livliv packages).
  // The player needs a WebGL2 canvas and a canvas never changes context
  // type, so it draws on its own overlay canvas in the same grid cell; the
  // mode toggle just switches which layer is visible.
  let player: Player | null = null;
  let glCanvas: HTMLCanvasElement | null = null;
  let mode: "plexus" | "character" = "plexus";

  function syncLayerVisibility(): void {
    canvas.classList.toggle("hidden", mode === "character");
    glCanvas?.classList.toggle("hidden", mode !== "character");
  }

  // The plexus draws into the backing store, which has to follow the layout
  // size (the player sizes its own canvas from CSS).
  const fitStage = (): void => {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  };
  new ResizeObserver(fitStage).observe(wrap);
  fitStage();

  const modeEl = document.getElementById("mode") as HTMLDivElement;
  const modeBtn = document.createElement("button");
  const importBtn = document.createElement("button");
  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = ".livliv,.zip";
  fileInput.style.display = "none";
  const syncModeBtn = (): void => {
    modeBtn.textContent = mode === "plexus" ? "plexus" : "character";
    modeBtn.classList.toggle("active", mode === "plexus");
    importBtn.textContent = player ? "change model" : "import model";
    importBtn.classList.toggle("active", mode === "character");
  };
  modeBtn.addEventListener("click", () => {
    mode = mode === "plexus" ? "character" : "plexus";
    syncModeBtn();
    syncLayerVisibility();
  });
  importBtn.addEventListener("click", () => fileInput.click());

  async function loadCharacter(files: FileList | File[]): Promise<void> {
    // Reuse the overlay canvas: dispose keeps its WebGL2 context, so the
    // browser's limit of ~16 contexts per page is never at risk.
    if (player) {
      player.dispose();
      player = null;
    }
    if (!glCanvas) {
      glCanvas = document.createElement("canvas");
      glCanvas.className = "gl-layer";
      wrap.append(glCanvas);
    }
    const p = new Player(glCanvas, { followPointer: false });
    await p.load(files);
    player = p;
    mode = "character";
    syncModeBtn();
    syncLayerVisibility();
  }
  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length) void loadCharacter(fileInput.files);
  });
  modeEl.append(modeBtn, importBtn, fileInput);
  syncModeBtn();
  // Debug hook for e2e assertions (read-only view of the renderer state).
  Object.defineProperty(window, "__plexusActivity", {
    get: () => (mode === "plexus" ? plexus.currentActivity : null),
  });
  Object.defineProperty(window, "__avatarMode", {
    get: () => (player ? mode : "plexus"),
  });

  // Parameter sliders are built per loaded model where meaningful; the relay
  // still accepts raw `params` and maps the anime-rig names onto player
  // params (see applyParams).
  const paramsEl = document.getElementById("params") as HTMLDivElement;
  const sliders = new Map<string, HTMLInputElement>();

  function applyParams(raw: Record<string, unknown>): void {
    if (player) {
      const p = player.params as unknown as Record<string, number>;
      for (const [k, v] of Object.entries(raw)) {
        const mapped = PLAYER_PARAMS[k];
        if (mapped && typeof v === "number") p[mapped] = v;
      }
    }
    for (const [k, v] of Object.entries(raw)) {
      const s = sliders.get(k);
      if (s && typeof v === "number") s.value = String(v);
    }
  }

  // anime-rig slider name -> LivLiv player param name (the player owns the
  // rest: gaze, vowel, body lean...). Angles map onto the -30..30 head turn.
  const PLAYER_PARAMS: Record<string, string> = {
    headYaw: "angleZ",
    headPitch: "angleX",
    headRoll: "angleY",
    eyeOpenL: "eyeLOpen",
    eyeOpenR: "eyeROpen",
    browRaise: "browLY",
    mouthOpen: "mouthOpen",
    mouthSmile: "smile",
  };

  // Emotion: expression on the character (when the model has it), tint on the
  // plexus accent either way.
  function applyExpression(name: string): void {
    plexus.setEmotion(name as EmotionName);
    if (player) {
      const id = EMOTION_TO_EXPRESSION[name] ?? "";
      if (!id || player.setExpression(id)) return;
      // Model lacks the id: fall back to neutral rather than stale face.
      player.setExpression(null);
    }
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
  for (const name of Object.keys(EMOTION_TO_EXPRESSION)) {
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
    if (mode === "plexus") {
      // Plexus: the mouth envelope swells the lower speaking band; face
      // tracking does not apply to the constellation.
      plexus.setMouth(mouth ?? 0);
      plexus.tick(dt);
      plexus.render();
    } else if (player) {
      // Character: our TTS/mic envelope drives the mouth; face tracking is
      // left to the player's own driver when enabled later.
      if (mouth !== null) player.params.mouthOpen = mouth;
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
          params?: Record<string, unknown>;
          expression?: string;
          activity?: string;
          tts?: { data: string };
        };
        if (msg.activity) {
          plexus.setActivity(msg.activity as ActivityName);
        }
        if (msg.params) {
          applyParams(msg.params as Record<string, unknown>);
        }
        if (msg.expression && msg.expression in EMOTION_TO_EXPRESSION) {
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
