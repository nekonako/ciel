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
  // True while a typed chat reply is streaming (drives the mouth pulse below).
  let typedSpeaking = false;
  function loop(now: number): void {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const mouth = lip.mouth();
    if (mode === "plexus") {
      // Plexus: the mouth envelope swells the lower speaking band; face
      // tracking does not apply to the constellation. Typed replies have no
      // TTS envelope, so while one streams we oscillate a small mouth pulse
      // to keep the face reading as speaking.
      const typed = typedSpeaking ? 0.2 + 0.2 * Math.sin(now / 90) : 0;
      plexus.setMouth(Math.max(mouth ?? 0, typed));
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
          playback?: string;
          event?: RelayEvent;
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
          // "remote" = voice daemon runs with --no-speaker; the page is the
          // audible output. Anything else = standalone, page stays silent.
          void lip.playWav(msg.tts.data, msg.playback === "remote");
        }
        if (msg.event) {
          handleRelayEvent(msg.event);
        }
      } catch { /* ignore malformed */ }
    });
  }

  // ---- chat panel ---------------------------------------------------------
  // Typed conversation with the shared "ciel" session on the server, plus a
  // transcript log fed by relay events from every channel (voice, CLI, page).
  interface RelayEvent {
    channel?: string;
    role?: string;
    text?: string;
    activity?: string;
  }

  const chatLog = document.getElementById("chat-log") as HTMLDivElement;
  const chatForm = document.getElementById("chat-form") as HTMLFormElement;
  const chatInput = document.getElementById("chat-input") as HTMLInputElement;
  const chatStatus = document.getElementById("chat-status") as HTMLDivElement;
  const serverInput = document.getElementById("chat-server") as HTMLInputElement;

  const qs = new URLSearchParams(location.search);
  const SERVER_KEY = "ciel-server-url";
  const serverBase = (): string =>
    (serverInput.value.trim() || "http://127.0.0.1:8080").replace(/\/+$/, "");
  serverInput.value =
    qs.get("server") ?? localStorage.getItem(SERVER_KEY) ?? "http://127.0.0.1:8080";
  serverInput.addEventListener("change", () => {
    localStorage.setItem(SERVER_KEY, serverBase());
  });
  const sessionId = qs.get("session") ?? "ciel";
  /** Run id of the pending approval gate (from the run_start frame), if any. */
  let pendingRunId: string | null = null;
  /** The approve/deny buttons currently on screen, if any. */
  let gateButtons: HTMLSpanElement | null = null;

  /** Append one transcript line; returns the text node for streaming updates. */
  function chatLine(channel: string, role: "user" | "assistant", text = ""): HTMLSpanElement {
    const line = document.createElement("div");
    line.className = `chat-line chat-${role}`;
    const badge = document.createElement("span");
    badge.className = "chat-chan";
    badge.textContent = channel;
    const body = document.createElement("span");
    body.className = "chat-text";
    body.textContent = text;
    line.append(badge, body);
    chatLog.appendChild(line);
    chatLog.scrollTop = chatLog.scrollHeight;
    return body;
  }

  /** Relay event: text -> log line; bare activity cue -> status + face. */
  function handleRelayEvent(ev: RelayEvent): void {
    const channel = ev.channel ?? "?";
    if (typeof ev.text === "string" && ev.text.length > 0) {
      chatLine(channel, ev.role === "assistant" ? "assistant" : "user", ev.text);
      return;
    }
    if (typeof ev.activity === "string") {
      if (ev.activity === "idle") {
        // Not an ActivityName preset: settle back to neutral and clear the cue.
        if (plexus.currentActivity === "speaking") plexus.setActivity("neutral");
        chatStatus.textContent = "";
      } else {
        plexus.setActivity(ev.activity as ActivityName);
        chatStatus.textContent = `${channel}: ${ev.activity}`;
      }
    }
  }

  /** Mouth/activity while a typed reply streams (no TTS envelope to follow). */
  function setTypedSpeaking(on: boolean): void {
    typedSpeaking = on;
    if (on) {
      plexus.setActivity("speaking");
      chatStatus.textContent = "page: thinking";
    } else {
      if (plexus.currentActivity === "speaking") plexus.setActivity("neutral");
      chatStatus.textContent = "";
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = chatInput.value.trim();
    if (!text) return;
    chatInput.value = "";
    void sendChat(text);
  });

  /** One typed turn: POST to the shared server session, stream the reply in. */
  async function sendChat(text: string): Promise<void> {
    chatLine("page", "user", text);
    const body = chatLine("page", "assistant");
    setTypedSpeaking(true);
    try {
      const res = await fetch(`${serverBase()}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "user", content: text }],
          session: sessionId,
          stream: true,
          // Chat runs through the agent loop: the assistant may inspect the
          // repo mid-conversation; activity renders inline like the CLI.
          agent: true,
        }),
      });
      if (!res.ok || !res.body) throw new Error(`server returned ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let acc = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let sep: number;
        while ((sep = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          for (const raw of block.split("\n")) {
            if (!raw.trim().startsWith("data:")) continue;
            const data = raw.trim().slice(5).trim();
            if (!data || data === "[DONE]") continue;
            try {
              const j = JSON.parse(data) as {
                ciel?: string;
                type?: string;
                id?: string;
                name?: string;
                ok?: boolean;
                approved?: boolean;
                content?: string;
                message?: string;
                choices?: { delta?: { content?: string } }[];
              };
              if (j.ciel === "agent") {
                agentActivity(j);
                continue;
              }
              const d = j.choices?.[0]?.delta?.content;
              if (d) {
                acc += d;
                body.textContent = acc;
                chatLog.scrollTop = chatLog.scrollHeight;
              }
            } catch { /* skip malformed frame */ }
          }
        }
      }
      if (!acc) body.textContent = "(empty reply)";
    } catch (err) {
      body.textContent = `error: ${err instanceof Error ? err.message : String(err)}`;
      body.parentElement?.classList.add("chat-error");
    } finally {
      setTypedSpeaking(false);
    }
  }

  /** One inline line of agent activity from the chat-as-agent loop. */
  function actLine(text: string): HTMLDivElement {
    const line = document.createElement("div");
    line.className = "chat-line chat-act";
    const span = document.createElement("span");
    span.className = "chat-text";
    span.textContent = text;
    line.appendChild(span);
    chatLog.appendChild(line);
    chatLog.scrollTop = chatLog.scrollHeight;
    return line;
  }

  /** Remove the approve/deny buttons from the last pending gate, if any. */
  function clearApprovalButtons(): void {
    gateButtons?.remove();
    gateButtons = null;
  }

  /**
   * Approve/deny buttons under an `awaiting_approval` line: a write tool is
   * paused server-side until the answer reaches the approve API. The CLI
   * prompts with y/n; this is the page's equivalent.
   */
  function addApprovalButtons(line: HTMLDivElement, runId: string): void {
    clearApprovalButtons();
    const wrap = document.createElement("span");
    wrap.className = "chat-approve";
    const decide = async (approve: boolean): Promise<void> => {
      wrap.replaceChildren(); // the gate resolves once — drop the buttons
      try {
        const res = await fetch(`${serverBase()}/v1/agent/runs/${runId}/approve`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ approve }),
        });
        chatStatus.textContent = res.ok
          ? approve
            ? "page: approved"
            : "page: denied"
          : "page: approve failed";
      } catch {
        chatStatus.textContent = "page: approve failed";
      }
    };
    for (const [label, approve] of [["approve", true], ["deny", false]] as const) {
      const btn = document.createElement("button");
      btn.textContent = label;
      btn.addEventListener("click", () => void decide(approve));
      wrap.appendChild(btn);
    }
    line.appendChild(wrap);
    gateButtons = wrap;
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  /** First non-empty line, cut to ~90 chars — same rule as the CLI. */
  function oneLine(s: string): string {
    const first = s.split("\n").map((l) => l.trim()).find((l) => l.length > 0) ?? "";
    return first.length > 90 ? `${first.slice(0, 89)}…` : first;
  }

  /** Agent activity frames riding the chat stream: render inline. */
  function agentActivity(j: Record<string, unknown>): void {
    switch (j.type) {
      case "run_start":
        pendingRunId = typeof j.id === "string" ? j.id : null;
        chatStatus.textContent = "page: working";
        break;
      case "tool_call": {
        const name = typeof j.name === "string" ? j.name : "tool";
        plexus.setActivity("thinking");
        chatStatus.textContent = `page: ${name}`;
        actLine(`⚙ ${name}`);
        break;
      }
      case "awaiting_approval": {
        const name = typeof j.name === "string" ? j.name : "tool";
        plexus.setActivity("thinking");
        chatStatus.textContent = "page: waiting approval";
        const line = actLine(`⚙ ${name} — waiting for your approval`);
        if (pendingRunId) addApprovalButtons(line, pendingRunId);
        break;
      }
      case "approval": {
        clearApprovalButtons();
        if (j.approved !== true) actLine("✗ denied");
        break;
      }
      case "tool_result": {
        const ok = j.ok !== false;
        const text = oneLine(String(j.content ?? ""));
        actLine(ok ? `✓ ${text}` : `✗ ${text}`);
        break;
      }
      case "error":
        actLine(`✗ ${String(j.message ?? "error")}`);
        break;
      case "done":
        clearApprovalButtons();
        pendingRunId = null;
        if (plexus.currentActivity === "thinking") plexus.setActivity("neutral");
        chatStatus.textContent = "";
        break;
      default:
        break;
    }
  }
}

boot();
