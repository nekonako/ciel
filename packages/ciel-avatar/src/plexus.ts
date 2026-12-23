// Plexus renderer: a constellation of drifting nodes that link when close.
// Activity presets retarget the swarm physics with smooth lerps, emotion
// tags tint the accent color, and a mouth envelope (0..1) swells the nodes
// in a lower band so TTS lip-sync reads as a "speaking" pulse.
//
// Wire fields consumed from the relay: {activity?, expression?, tts?}.
// Presets live page-side on purpose: tuning them needs no rebuild of ciel.

export type ActivityName =
  | "neutral"
  | "listening"
  | "thinking"
  | "writing"
  | "using_tool"
  | "debugging"
  | "speaking"
  | "error";

export type EmotionName =
  | "neutral"
  | "joy"
  | "sad"
  | "angry"
  | "surprised"
  | "smug"
  | "shy";

/** Warm-neutral palette (base00-base0F scheme shared with the rest of ciel). */
const BG = "#1B1B1C";
const NODE = "#E9DCCB";
const PALETTE: Record<string, [number, number, number]> = {
  gold: [197, 164, 119], // #C5A477 primary
  strong: [233, 220, 203], // #E9DCCB
  lavender: [154, 135, 152], // #9A8798
  sage: [162, 170, 160], // #A2AAA0
  rose: [184, 137, 145], // #B88991
  terracotta: [209, 154, 128], // #D19A80
  blue: [137, 149, 165], // #8995A5 dusty blue
  olive: [146, 155, 124], // #929B7C
};

interface Preset {
  connect: number; // link distance in normalized units
  drift: number; // wandering force scale
  jitter: number; // random acceleration scale
  corePull: number; // attraction toward the center
  orbit: number; // tangential swirl around the center
  rogue: number; // nodes that wander free of the swarm
  alpha: number; // line opacity scale
  color: string; // accent for links
}

const PRESETS: Record<ActivityName, Preset> = {
  neutral: { connect: 0.17, drift: 1.0, jitter: 0.06, corePull: 0.0, orbit: 0.0, rogue: 0, alpha: 1.0, color: "gold" },
  listening: { connect: 0.18, drift: 0.7, jitter: 0.04, corePull: 0.06, orbit: 0.0, rogue: 0, alpha: 1.0, color: "gold" },
  thinking: { connect: 0.15, drift: 0.35, jitter: 0.02, corePull: 0.22, orbit: 0.5, rogue: 0, alpha: 0.75, color: "lavender" },
  writing: { connect: 0.16, drift: 0.8, jitter: 0.55, corePull: 0.05, orbit: 0.0, rogue: 0, alpha: 0.95, color: "strong" },
  using_tool: { connect: 0.2, drift: 0.5, jitter: 0.08, corePull: 0.55, orbit: 0.0, rogue: 0, alpha: 1.0, color: "sage" },
  debugging: { connect: 0.12, drift: 1.0, jitter: 1.2, corePull: 0.0, orbit: 0.0, rogue: 10, alpha: 0.9, color: "rose" },
  speaking: { connect: 0.17, drift: 0.6, jitter: 0.06, corePull: 0.0, orbit: 0.0, rogue: 0, alpha: 1.0, color: "gold" },
  error: { connect: 0.13, drift: 1.4, jitter: 1.6, corePull: 0.0, orbit: 0.0, rogue: 6, alpha: 0.6, color: "terracotta" },
};

/** Emotion tint: overrides the activity accent while it lasts. */
const EMOTION_COLOR: Record<EmotionName, string | null> = {
  neutral: null,
  joy: "strong",
  sad: "blue",
  angry: "rose",
  surprised: "terracotta",
  smug: "gold",
  shy: "rose",
};

const STALE_AFTER_S = 10; // no activity event for this long -> neutral
const NODE_COUNT = 90;
const MARGIN = 0.05;
const MOUTH_BAND = 0.6; // nodes below this (y > 0.6) react to the mouth

interface Node {
  x: number;
  y: number;
  vx: number;
  vy: number;
  phase: number;
  speed: number;
}

export class PlexusRenderer {
  private ctx: CanvasRenderingContext2D;
  private nodes: Node[] = [];
  private time = 0;
  private cur: Preset;
  private target: Preset;
  private curColor: [number, number, number];
  private targetColor: [number, number, number];
  private activity: ActivityName = "neutral";
  private lastActivityAt = 0;
  private emotion: EmotionName = "neutral";
  private mouth = 0;
  private burst = 0; // remaining seconds of an error burst

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("canvas 2d unavailable");
    this.ctx = ctx;
    this.cur = { ...PRESETS.neutral };
    this.target = { ...PRESETS.neutral };
    this.curColor = [...PALETTE.gold];
    this.targetColor = [...PALETTE.gold];
    const rng = mulberry32(20261224);
    for (let i = 0; i < NODE_COUNT; i++) {
      this.nodes.push({
        x: 0.08 + rng() * 0.84,
        y: 0.08 + rng() * 0.84,
        vx: 0,
        vy: 0,
        phase: rng() * Math.PI * 2,
        speed: 0.4 + rng() * 0.8,
      });
    }
  }

  /** Apply an activity preset (lerped) and reset the staleness timer. */
  setActivity(name: ActivityName): void {
    const preset = PRESETS[name];
    if (!preset) return;
    this.activity = name;
    this.lastActivityAt = this.time;
    this.target = { ...preset };
    this.targetColor = [...PALETTE[preset.color]];
    if (name === "error") {
      // One-shot outward kick so the failure reads as a glitch, not a mood.
      this.burst = 0.6;
      for (const n of this.nodes) {
        const dx = n.x - 0.5;
        const dy = n.y - 0.5;
        const d = Math.hypot(dx, dy) || 1;
        n.vx += (dx / d) * (0.25 + Math.random() * 0.35);
        n.vy += (dy / d) * (0.25 + Math.random() * 0.35);
      }
    }
  }

  /** Emotion tag from the LLM: tints the accent, or null to use the preset. */
  setEmotion(name: EmotionName): void {
    this.emotion = name;
  }

  /** 0..1 mouth envelope (TTS or mic); drives the lower speaking band. */
  setMouth(level: number): void {
    this.mouth = Math.max(0, Math.min(1, level));
  }

  get currentActivity(): ActivityName {
    return this.activity;
  }

  tick(dt: number): void {
    this.time += dt;
    // Staleness fallback: an idle avatar settles back to neutral.
    if (this.activity !== "neutral" && this.time - this.lastActivityAt > STALE_AFTER_S) {
      this.setActivity("neutral");
    }
    this.burst = Math.max(0, this.burst - dt);
    // Ease numeric fields and the accent color toward their targets.
    const k = Math.min(1, dt * 3);
    for (const f of ["connect", "drift", "jitter", "corePull", "orbit", "alpha"] as const) {
      this.cur[f] += (this.target[f] - this.cur[f]) * k;
    }
    this.cur.rogue += (this.target.rogue - this.cur.rogue) * k;
    for (let i = 0; i < 3; i++) {
      this.curColor[i] += (this.targetColor[i] - this.curColor[i]) * k;
    }

    const c = this.cur;
    const rogueN = Math.floor(this.cur.rogue);
    for (let i = 0; i < this.nodes.length; i++) {
      const n = this.nodes[i];
      const rogue = i < rogueN;
      const t = this.time * n.speed + n.phase;
      let ax = Math.cos(t) * c.drift * 0.05;
      let ay = Math.sin(t * 0.9 + n.phase) * c.drift * 0.05;
      ax += (Math.random() - 0.5) * c.jitter * 0.9;
      ay += (Math.random() - 0.5) * c.jitter * 0.9;
      if (!rogue) {
        ax += (0.5 - n.x) * c.corePull * 1.5;
        ay += (0.5 - n.y) * c.corePull * 1.5;
        // Swirl: perpendicular to the radius from the center.
        ax += -(n.y - 0.5) * c.orbit * 1.2;
        ay += (n.x - 0.5) * c.orbit * 1.2;
      } else {
        // Rogue nodes random-walk wide and ignore the swarm forces.
        ax += (Math.random() - 0.5) * 1.5;
        ay += (Math.random() - 0.5) * 1.5;
      }
      n.vx += ax * dt;
      n.vy += ay * dt;
      const damp = Math.exp(-1.6 * dt);
      n.vx *= damp;
      n.vy *= damp;
      n.x += n.vx * dt;
      n.y += n.vy * dt;
      const m = rogue ? 0.02 : MARGIN;
      if (n.x < m) { n.x = m; n.vx = Math.abs(n.vx) * 0.7; }
      else if (n.x > 1 - m) { n.x = 1 - m; n.vx = -Math.abs(n.vx) * 0.7; }
      if (n.y < m) { n.y = m; n.vy = Math.abs(n.vy) * 0.7; }
      else if (n.y > 1 - m) { n.y = 1 - m; n.vy = -Math.abs(n.vy) * 0.7; }
    }
  }

  render(): void {
    const { ctx, canvas } = this;
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, W, H);

    const accent = EMOTION_COLOR[this.emotion]
      ? PALETTE[EMOTION_COLOR[this.emotion] as string]
      : this.curColor;
    const [ar, ag, ab] = accent.map(Math.round);
    const connect = this.cur.connect;
    const alphaScale = this.cur.alpha * (this.burst > 0 ? 0.25 : 1);

    // Links first (under the nodes), alpha falls off with distance.
    ctx.lineWidth = 1;
    for (let i = 0; i < this.nodes.length; i++) {
      const a = this.nodes[i];
      for (let j = i + 1; j < this.nodes.length; j++) {
        const b = this.nodes[j];
        const dx = (a.x - b.x) * (W / H > 1 ? W / H : 1); // keep aspect roughly circular
        const dy = a.y - b.y;
        const d = Math.hypot(dx, dy);
        if (d >= connect) continue;
        const t = 1 - d / connect;
        const alpha = Math.pow(t, 1.5) * 0.7 * alphaScale;
        if (alpha < 0.02) continue;
        ctx.strokeStyle = `rgba(${ar},${ag},${ab},${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.moveTo(a.x * W, a.y * H);
        ctx.lineTo(b.x * W, b.y * H);
        ctx.stroke();
      }
    }

    // Nodes, with the mouth band swelling while speaking.
    const m = this.mouth;
    for (const n of this.nodes) {
      let x = n.x;
      let y = n.y;
      let r = 2.4;
      if (m > 0.02 && y > MOUTH_BAND) {
        const k = (y - MOUTH_BAND) / (1 - MOUTH_BAND);
        y += m * 0.05 * k;
        x += (x - 0.5) * m * 0.1 * k;
        r += m * k * 1.8;
      }
      ctx.fillStyle = NODE;
      ctx.globalAlpha = 0.95;
      ctx.beginPath();
      ctx.arc(x * W, y * H, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    }
  }
}

/** Tiny deterministic RNG so the initial layout is stable between reloads. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
