export const PARAM_NAMES = [
  "headYaw", "headPitch", "headRoll", "bodyLean", "bodySway", "browRaise", "browAngry",
  "eyeOpenL", "eyeOpenR", "eyeWide", "eyeSquint", "pupilX", "pupilY", "browTwitchL", "browTwitchR",
  "mouthOpen", "mouthSmile", "mouthPout", "blush", "tear", "ahoge",
] as const;
export type ParamName = (typeof PARAM_NAMES)[number];
export type Params = Record<ParamName, number>;
export const IDLE_PARAMS: Params = Object.fromEntries(
  PARAM_NAMES.map((n) => [n, 0]),
) as Params;
export interface LayerDef {
  file: string;
  anchor: "static" | "head";
  parallax?: number;
}
export interface RigJson {
  width: number;
  height: number;
  headPivot: [number, number];
  headShift?: { x: number; y: number };
  headRollMax?: number;
  layers: LayerDef[];
}

export const EXPRESSIONS: Record<string, Partial<Params>> = {
  neutral: {},
  joy: { mouthSmile: 0.8, blush: 0.5, browRaise: 0.3 },
  sad: { mouthSmile: -0.6, browRaise: -0.4, eyeSquint: 0.35, blush: 0 },
  angry: { browAngry: 0.8, eyeSquint: 0.4, mouthSmile: -0.5 },
  surprised: { browRaise: 0.7, mouthOpen: 0.6, eyeSquint: 0 },
  smug: { browRaise: 0.35, mouthSmile: 0.5, eyeSquint: 0.5, headRoll: -0.3 },
  shy: { blush: 1, eyeSquint: 0.6, mouthSmile: 0.3, headPitch: 0.5 },
};
export function applyTrack(p: Params, track: Partial<Params>, rate = 0.25): void {
  for (const name of PARAM_NAMES) {
    const cur: number = p[name] ?? 0;
    const target: number = track[name] ?? 0;
    p[name] = cur + (target - cur) * rate;
  }
}
