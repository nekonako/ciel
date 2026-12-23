import { IDLE_PARAMS, type Params, type RigJson } from "./rig";

export function clamp(v: number, lo = -1, hi = 1): number {
  return Math.min(hi, Math.max(lo, v));
}

type Anchor = "static" | "head";

interface LayerDef {
  file: string;
  anchor: Anchor;
  parallax?: number;
}

// Draw order back-to-front. Feature slots reference generated per-side / per-viseme PNGs.
const ORDER: { slot: string; files: string[]; anchor: Anchor; parallax?: number }[] = [
  { slot: "hair_back", files: ["hair_back.png"], anchor: "static", parallax: 0.3 },
  { slot: "body", files: ["body.png"], anchor: "static", parallax: 0 },
  { slot: "face", files: ["face.png"], anchor: "head" },
  { slot: "ears", files: ["ears.png"], anchor: "head" },
  { slot: "blush", files: ["blush_L.png", "blush_R.png"], anchor: "head" },
  { slot: "eye", files: ["eye_open_L.png", "eye_closed_L.png", "eye_open_R.png", "eye_closed_R.png"], anchor: "head" },
  { slot: "brow", files: ["brow_L.png", "brow_R.png"], anchor: "head" },
  { slot: "mouth", files: ["mouth_a.png", "mouth_closed.png", "mouth_frown.png", "mouth_i.png", "mouth_o.png", "mouth_smile.png", "mouth_u.png"], anchor: "head" },
  { slot: "hair_front", files: ["hair_front.png"], anchor: "head" },
  { slot: "ahoge", files: ["ahoge.png"], anchor: "head" },
];

export class AvatarRenderer {
  private ctx: CanvasRenderingContext2D;
  private imgs = new Map<string, HTMLImageElement>();
  private p: Params = { ...IDLE_PARAMS };
  private t = 0;
  private nextBlink = 2;
  private blinkT = -1;

  constructor(private canvas: HTMLCanvasElement, private rig: RigJson) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("canvas 2d unavailable");
    this.ctx = ctx;
  }

  async load(): Promise<void> {
    const files = new Set<string>();
    for (const o of ORDER) for (const f of o.files) files.add(f);
    await Promise.all(
      [...files].map(async (f) => {
        const img = new Image();
        img.src = `character/${f}`;
        await img.decode();
        this.imgs.set(f, img);
      }),
    );
  }

  set(p: Partial<Params>): void {
    Object.assign(this.p, p);
  }

  tick(dt: number): void {
    this.t += dt;
    const idle: Partial<Params> = {
      bodySway: 0.05 * Math.sin(this.t * 0.8),
      ahoge: 0.15 * Math.sin(this.t * 1.7),
    };
    for (const [k, v] of Object.entries(idle)) {
      this.p[k as keyof Params] += (v - this.p[k as keyof Params]) * 0.05;
    }
    // auto-blink
    if (this.blinkT >= 0) {
      this.blinkT += dt;
      if (this.blinkT > 0.16) this.blinkT = -1;
    } else if (this.t > this.nextBlink) {
      this.blinkT = 0;
      this.nextBlink = this.t + 2.5 + Math.random() * 3.5;
    }
  }

  render(): void {
    const { ctx } = this;
    const { width: W, height: H } = this.rig;
    const p = this.p;
    ctx.clearRect(0, 0, W, H);
    const [hx, hy] = this.rig.headPivot;
    const rollMax = this.rig.headRollMax ?? 0.1;

    const bodyX = p.bodyLean * 18 + p.bodySway * 8;
    const bodyY = Math.abs(p.bodySway) * 4;
    const headX = hx + bodyX + p.headYaw * (this.rig.headShift?.x ?? 30);
    const headY = hy + bodyY + p.headPitch * (this.rig.headShift?.y ?? 14);
    const roll = p.headRoll * rollMax;

    for (const o of ORDER) {
      const head = o.anchor === "head";
      ctx.save();
      if (head) {
        ctx.translate(headX, headY);
        ctx.rotate(roll);
        ctx.translate(-hx, -hy);
      } else {
        const par = o.parallax ?? 0;
        ctx.translate(bodyX * par, bodyY * par * 0.5);
      }
      this.drawSlot(o.slot, o);
      ctx.restore();
    }
  }

  private img(name: string): HTMLImageElement | undefined {
    return this.imgs.get(name);
  }

  private blit(name: string, dx = 0, dy = 0, sx = 1, sy = 1, rot = 0, cx = 0, cy = 0, alpha = 1): void {
    const img = this.img(name);
    if (!img) return;
    const { ctx } = this;
    ctx.save();
    ctx.globalAlpha = clamp(alpha, 0, 1);
    ctx.translate(cx + dx, cy + dy);
    ctx.rotate(rot);
    ctx.scale(sx, sy);
    ctx.translate(-cx, -cy);
    ctx.drawImage(img, 0, 0);
    ctx.restore();
  }

  private drawSlot(slot: string, o: { files: string[] }): void {
    const p = this.p;
    switch (slot) {
      case "blush": {
        const a = clamp(p.blush, 0, 1);
        this.blit(o.files[0], 0, 0, 1, 1, 0, 0, 0, a);
        this.blit(o.files[1], 0, 0, 1, 1, 0, 0, 0, a);
        break;
      }
      case "eye": {
        const manual = clamp(p.eyeSquint, 0, 1);
        const auto = this.blinkT >= 0 ? 1 : 0;
        const blink = clamp(Math.max(manual, auto), 0, 1);
        // open eyes fade out as they close
        const openA = 1 - blink;
        this.blit(o.files[0], 0, 0, 1, 1, 0, 0, 0, openA);
        this.blit(o.files[2], 0, 0, 1, 1, 0, 0, 0, openA);
        if (blink > 0) {
          this.blit(o.files[1], 0, 0, 1, 1, 0, 0, 0, blink);
          this.blit(o.files[3], 0, 0, 1, 1, 0, 0, 0, blink);
        }
        break;
      }
      case "brow": {
        const raise = clamp(p.browRaise, -1, 1) * 10;
        const angL = clamp(p.browAngry * 0.18, -0.3, 0.3) + clamp(p.browTwitchL, -1, 1) * 0.08;
        const angR = -clamp(p.browAngry * 0.18, -0.3, 0.3) - clamp(p.browTwitchR, -1, 1) * 0.08;
        this.blit(o.files[0], 0, -raise, 1, 1, angL, 425, 285);
        this.blit(o.files[1], 0, -raise, 1, 1, angR, 295, 285);
        break;
      }
      case "mouth": {
        const open = clamp(p.mouthOpen, 0, 1);
        let f = "mouth_closed.png";
        if (open > 0.8) f = "mouth_o.png";
        else if (open > 0.5) f = "mouth_a.png";
        else if (open > 0.2) f = "mouth_i.png";
        if (p.mouthPout > 0.5) f = "mouth_u.png";
        else if (p.mouthSmile > 0.5 && open < 0.3) f = "mouth_smile.png";
        else if (p.mouthSmile < -0.5 && open < 0.3) f = "mouth_frown.png";
        const sy = 0.85 + open * 0.45;
        const sx = 1 + p.mouthPout * 0.12 + clamp(p.mouthSmile, 0, 1) * 0.1;
        this.blit(f, 0, open * 4, sx, sy, 0, 360, 440);
        break;
      }
      case "ahoge": {
        const sway = clamp(p.ahoge, -1, 1) * 0.2;
        this.blit(o.files[0], 0, 0, 1, 1, sway, 380, 175);
        break;
      }
      default:
        this.blit(o.files[0]);
    }
  }
}
