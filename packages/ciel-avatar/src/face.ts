// Webcam face tracking -> avatar parameters.
// MediaPipe Face Landmarker gives ARKit blendshapes for the face, plus raw
// landmarks we use for a coarse head yaw/roll estimate.
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

// Subset of the LivLiv player param names (plus a few extras the relay may
// push) the face tracker fills in.
type Params = {
  headYaw?: number;
  headRoll?: number;
  browRaise?: number;
  browAngry?: number;
  eyeOpenL?: number;
  eyeOpenR?: number;
  eyeWide?: number;
  eyeSquint?: number;
  mouthOpen?: number;
  mouthSmile?: number;
  mouthPout?: number;
};

const clamp = (v: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));

function avg(pts: { x: number; y: number }[], idx: number[]): { x: number; y: number } {
  let x = 0;
  let y = 0;
  for (const i of idx) {
    x += pts[i].x;
    y += pts[i].y;
  }
  return { x: x / idx.length, y: y / idx.length };
}

export class FaceTracker {
  private lm: FaceLandmarker | null = null;
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private lastDetect = 0;
  enabled = false;

  async enable(): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
    });
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = this.stream;
    await video.play();
    this.video = video;
    const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
    this.lm = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "/models/face_landmarker.task" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
    });
    this.enabled = true;
  }

  disable(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video = null;
    this.lm?.close();
    this.lm = null;
    this.enabled = false;
  }

  /** Per-frame params from the webcam, or null when tracking is off/no face. */
  tick(now: number): Partial<Params> | null {
    if (!this.enabled || !this.lm || !this.video || this.video.readyState < 2) return null;
    if (now - this.lastDetect < 33) return null; // ~30 fps is plenty
    this.lastDetect = now;
    const res = this.lm.detectForVideo(this.video, now);
    const shapes = res.faceBlendshapes?.[0]?.categories;
    const pts = res.faceLandmarks?.[0];
    if (!shapes || !pts) return null;
    const bs: Record<string, number> = {};
    for (const c of shapes) bs[c.categoryName] = c.score;
    const g = (n: string) => bs[n] ?? 0;

    const eyeL = avg(pts, [33, 133, 159, 145]);
    const eyeR = avg(pts, [362, 263, 386, 374]);
    const nose = pts[1];
    const dist = Math.hypot(eyeL.x - eyeR.x, eyeL.y - eyeR.y) || 1e-6;
    const yaw = clamp(((nose.x - (eyeL.x + eyeR.x) / 2) / dist) * 2.2, -1, 1);
    const roll = clamp(Math.atan2(eyeR.y - eyeL.y, eyeR.x - eyeL.x) / 0.35, -1, 1);

    return {
      headYaw: yaw,
      headRoll: roll,
      browRaise: clamp(g("browInnerUp")),
      browAngry: clamp((g("browDownLeft") + g("browDownRight")) / 2),
      eyeOpenL: 1 - clamp(g("eyeBlinkLeft")),
      eyeOpenR: 1 - clamp(g("eyeBlinkRight")),
      eyeWide: (g("eyeWideLeft") + g("eyeWideRight")) / 2,
      eyeSquint: (g("eyeSquintLeft") + g("eyeSquintRight")) / 2,
      mouthOpen: clamp(g("jawOpen") * 1.3),
      mouthSmile: (g("mouthSmileLeft") + g("mouthSmileRight")) / 2,
      mouthPout: clamp(g("mouthPucker")),
    };
  }
}
