// Puppet pose state machine: per-face target poses, smoothing, idle
// generators (breath, blink, gaze drift, sway, wind) and the hair spring
// chains from `rig.hair`. Produces one `RenderPose` per frame for the
// renderer; everything here is plain CPU maths, no GPU knowledge.

use std::collections::HashMap;

use crate::Face;

use super::model::Rig;

/// Target pose for one face, before idle modulation. Units per Appendix D:
/// angles −30..30, eye/ball/brow/vowel in their API ranges.
#[derive(Clone, Copy, Debug)]
pub struct PoseTarget {
    /// Yaw, head left/right (+ = image right).
    pub angle_x: f32,
    /// Pitch (+ = chin up / look up).
    pub angle_y: f32,
    /// Roll (+ = tilt toward image right).
    pub angle_z: f32,
    pub eye_open: f32,
    /// + = look toward image right.
    pub eye_ball_x: f32,
    /// + = look up.
    pub eye_ball_y: f32,
    /// + = raised.
    pub brow_l: f32,
    pub brow_r: f32,
    pub mouth_open: f32,
    /// −1 round (o/u) .. +1 wide (i/e).
    pub vowel: f32,
    pub smile: f32,
    /// Expression id, "" = none.
    pub expr: &'static str,
}

impl Default for PoseTarget {
    fn default() -> Self {
        Self {
            angle_x: 0.0,
            angle_y: 0.0,
            angle_z: 0.0,
            eye_open: 1.0,
            eye_ball_x: 0.0,
            eye_ball_y: 0.0,
            brow_l: 0.0,
            brow_r: 0.0,
            mouth_open: 0.0,
            vowel: 0.0,
            smile: 0.0,
            expr: "",
        }
    }
}

/// The face -> pose map. `t` is global seconds (oscillators), `since` is
/// seconds since this face started (decays/gasps).
pub fn base_pose(face: Face, t: f32, since: f32) -> PoseTarget {
    let mut p = PoseTarget::default();
    match face {
        Face::Idle => {
            p.smile = 0.08;
            // Brows ride the breath cycle — tiny, but they keep the face
            // from reading as a poster.
            let br = 0.5 + 0.5 * (t * 1.85).sin();
            p.brow_l = 0.04 + 0.05 * br;
            p.brow_r = 0.04 + 0.05 * br;
        }
        Face::Thinking => {
            p.angle_y = 6.0;
            p.angle_z = 3.5 * (t * 0.4).sin();
            p.eye_ball_y = 0.55;
            p.brow_r = 0.3;
            p.brow_l = 0.1;
        }
        Face::ToolUse => {
            p.eye_ball_x = 0.35;
            p.eye_ball_y = -0.35;
            p.eye_open = 0.7;
            p.mouth_open = 0.12;
            p.brow_l = -0.12;
            p.brow_r = -0.18;
        }
        Face::Writing => {
            p.mouth_open = 0.12 + 0.28 * (t * 9.0).sin().abs();
            p.vowel = (t * 5.3).sin() * 0.8;
            p.eye_open = 0.92;
            p.angle_y = 2.0 * (t * 1.7).sin();
            p.brow_l = -0.2;
            p.brow_r = -0.2;
        }
        Face::DebugFail => {
            p.expr = "sad";
            p.brow_l = -0.5;
            p.brow_r = -0.5;
            p.angle_y = -8.0;
            p.mouth_open = 0.15;
            p.eye_open = 0.85;
        }
        Face::Error => {
            p.expr = "surprised";
            p.mouth_open = 0.8 * (-since * 1.2).exp() + 0.2;
            p.eye_open = 1.0;
            p.eye_ball_y = 0.2;
            p.brow_l = 0.6;
            p.brow_r = 0.6;
            p.angle_y = -2.0;
        }
        Face::Done => {
            p.expr = "smile";
            p.smile = 0.8;
            p.eye_open = 0.85;
            p.mouth_open = 0.2;
            p.angle_z = 3.0 * (t * 2.0).sin();
            p.brow_l = 0.25;
            p.brow_r = 0.25;
            p.angle_y = 1.2 * (t * 3.0).sin();
        }
        Face::Shy => {
            // Look down and slightly away, head tilted with a nervous
            // wobble, eyes squeezed shut for the hold, tiny pursed smile.
            // A held half-open lid crossfades open art through the closed
            // art and reads as a ghost, so the hold is fully closed.
            p.angle_y = -5.5;
            p.angle_x = -3.0 + 1.1 * (t * 1.7).sin();
            p.angle_z = 5.0 + 1.3 * (t * 1.1).sin();
            p.eye_open = 0.0;
            p.eye_ball_x = -0.4 + 0.08 * (t * 2.3).sin();
            p.eye_ball_y = -0.3;
            p.mouth_open = 0.04;
            p.vowel = -0.25;
            p.smile = 0.45;
            p.brow_l = 0.35;
            p.brow_r = 0.35;
        }
    }
    p
}

/// What the renderer consumes each frame (all in canvas pixels unless noted).
pub struct RenderPose {
    pub angle_x: f32,
    pub angle_y: f32,
    pub angle_z: f32,
    pub eye_l: f32,
    pub eye_r: f32,
    pub eye_ball_x: f32,
    pub eye_ball_y: f32,
    pub brow_l: f32,
    pub brow_r: f32,
    pub mouth_open: f32,
    pub vowel: f32,
    pub smile: f32,
    /// 0..1 strength of the procedural blush overlays (shy face).
    pub blush: f32,
    /// Expression id -> weight (only entries > 0.01).
    pub expr: HashMap<String, f32>,
    /// 0..1 breathing cycle.
    pub breath: f32,
    /// Body sway offset, pixels.
    pub sway: f32,
    /// Whole-head drift translation (drift rig), pixels.
    pub head_dx: f32,
    pub head_dy: f32,
    /// Hair spring offsets per group (front/back/side), pixels.
    pub hair_front: [f32; 2],
    pub hair_back: [f32; 2],
    pub hair_side: [f32; 2],
}

impl Default for RenderPose {
    fn default() -> Self {
        Self {
            angle_x: 0.0,
            angle_y: 0.0,
            angle_z: 0.0,
            eye_l: 1.0,
            eye_r: 1.0,
            eye_ball_x: 0.0,
            eye_ball_y: 0.0,
            brow_l: 0.0,
            brow_r: 0.0,
            mouth_open: 0.0,
            vowel: 0.0,
            smile: 0.0,
            blush: 0.0,
            expr: HashMap::new(),
            breath: 0.0,
            sway: 0.0,
            head_dx: 0.0,
            head_dy: 0.0,
            hair_front: [0.0; 2],
            hair_back: [0.0; 2],
            hair_side: [0.0; 2],
        }
    }
}

/// Two-stage damped spring chain (matches `[k1, c1, gain, k2, c2]`).
#[derive(Default)]
struct Spring {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    x2: f32,
    y2: f32,
    vx2: f32,
    vy2: f32,
}

impl Spring {
    /// `target` is in canvas pixels (the drive the hair should follow);
    /// `limit` clamps the final swing radius.
    fn step(&mut self, target: [f32; 2], c: &[f32; 5], dt: f32, limit: f32) {
        let [k1, c1, gain, k2, c2] = *c;
        let tx = target[0] * gain;
        let ty = target[1] * gain;
        // Stage 1: follows the drive.
        self.vx += (k1 * (tx - self.x) - c1 * self.vx) * dt;
        self.x += self.vx * dt;
        self.vy += (k1 * (ty - self.y) - c1 * self.vy) * dt;
        self.y += self.vy * dt;
        // Stage 2: lags stage 1 (the long-hair tip).
        self.vx2 += (k2 * (self.x - self.x2) - c2 * self.vx2) * dt;
        self.x2 += self.vx2 * dt;
        self.vy2 += (k2 * (self.y - self.y2) - c2 * self.vy2) * dt;
        self.y2 += self.vy2 * dt;
        let m = (self.x2 * self.x2 + self.y2 * self.y2).sqrt();
        if m > limit && m > 0.0 {
            let s = limit / m;
            self.x2 *= s;
            self.y2 *= s;
        }
    }
}

#[derive(Default)]
struct Blink {
    next: f32,
    /// -1 = open, otherwise 0..1 progress through one blink.
    phase: f32,
    double: bool,
}

#[derive(Default)]
struct Gaze {
    x: f32,
    y: f32,
    tx: f32,
    ty: f32,
    next: f32,
}

#[derive(Default)]
pub struct PuppetState {
    t: f32,
    rng: u64,
    // smoothed parameters
    angle_x: f32,
    angle_y: f32,
    angle_z: f32,
    eye_open: f32,
    eye_ball_x: f32,
    eye_ball_y: f32,
    brow_l: f32,
    brow_r: f32,
    mouth_open: f32,
    vowel: f32,
    smile: f32,
    blush_w: f32,
    expr_weights: HashMap<String, f32>,
    expr_target: String,
    // idle generators
    blink: Blink,
    gaze: Gaze,
    // slow head-tilt events (roll), like gaze drift but much rarer
    tilt_next: f32,
    tilt_z: f32,
    tilt_target: f32,
    // hair springs
    front: Spring,
    back: Spring,
    side: Spring,
    // head-motion tracking for spring drive
    prev_head: [f32; 2],
    head_vel: [f32; 2],
    head_acc: [f32; 2],
    // face tracking for envelopes
    cur_face: Option<Face>,
    face_since_t: f32,
    face_since: f32,
}

impl PuppetState {
    pub fn new(seed: u64) -> Self {
        Self {
            t: 0.0,
            rng: seed | 1,
            angle_x: 0.0,
            angle_y: 0.0,
            angle_z: 0.0,
            eye_open: 1.0,
            eye_ball_x: 0.0,
            eye_ball_y: 0.0,
            brow_l: 0.0,
            brow_r: 0.0,
            mouth_open: 0.0,
            vowel: 0.0,
            smile: 0.0,
            expr_weights: HashMap::new(),
            expr_target: String::new(),
            blink: Blink {
                next: 2.0,
                phase: -1.0,
                double: false,
            },
            gaze: Gaze {
                next: 1.5,
                ..Default::default()
            },
            tilt_next: 6.0,
            ..Default::default()
        }
    }

    fn rand(&mut self, n: u64) -> f64 {
        self.rng = self
            .rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.rng >> 33) % n) as f64 / n as f64
    }

    fn ease(cur: &mut f32, target: f32, rate: f32, dt: f32) {
        let k = 1.0 - (-rate * dt).exp();
        *cur += (target - *cur) * k;
    }

    /// Advance one frame and produce the render pose.
    pub fn step(&mut self, dt: f32, face: Face, rig: &Rig, head_rx: f32, head_ry: f32) -> RenderPose {
        self.t += dt;
        let t = self.t;
        self.set_face(face);
        let target = base_pose(face, t, self.face_since);

        // --- smoothing toward the face target -------------------------------
        Self::ease(&mut self.angle_x, target.angle_x, 6.0, dt);
        Self::ease(&mut self.angle_y, target.angle_y, 6.0, dt);
        Self::ease(&mut self.angle_z, target.angle_z, 6.0, dt);
        Self::ease(&mut self.eye_open, target.eye_open, 14.0, dt);
        Self::ease(&mut self.eye_ball_x, target.eye_ball_x, 10.0, dt);
        Self::ease(&mut self.eye_ball_y, target.eye_ball_y, 10.0, dt);
        Self::ease(&mut self.brow_l, target.brow_l, 8.0, dt);
        Self::ease(&mut self.brow_r, target.brow_r, 8.0, dt);
        Self::ease(&mut self.mouth_open, target.mouth_open, 16.0, dt);
        Self::ease(&mut self.vowel, target.vowel, 12.0, dt);
        Self::ease(&mut self.smile, target.smile, 4.0, dt);
        let blush_target = if face == Face::Shy { 1.0 } else { 0.0 };
        Self::ease(&mut self.blush_w, blush_target, 2.5, dt);

        // --- expression cross-fade ------------------------------------------
        let want = target.expr.to_string();
        if want != self.expr_target {
            self.expr_target = want;
        }
        let rate = 5.0 * dt;
        if self.expr_target.is_empty() {
            self.expr_weights
                .retain(|_, w| {
                    *w -= rate;
                    *w > 0.01
                });
        } else {
            match self.expr_weights.get_mut(&self.expr_target) {
                Some(w) => *w = (*w + rate).min(1.0),
                None => {
                    self.expr_weights
                        .insert(self.expr_target.clone(), rate.min(1.0));
                }
            }
            // Non-targets fade out; the target keeps its full weight.
            self.expr_weights
                .retain(|id, w| {
                    if *id == self.expr_target {
                        return true;
                    }
                    *w -= rate;
                    *w > 0.01
                });
        }

        // --- idle: blink -----------------------------------------------------
        let mut blink = 1.0f32;
        self.blink.next -= dt;
        if self.blink.next <= 0.0 && self.blink.phase < 0.0 {
            self.blink.phase = 0.0;
            self.blink.double = self.rand(5) < 0.2;
        }
        if self.blink.phase >= 0.0 {
            // close 0.06s, hold 0.03s, open 0.10s
            self.blink.phase += dt;
            let ph = self.blink.phase;
            blink = if ph < 0.06 {
                1.0 - ph / 0.06
            } else if ph < 0.09 {
                0.0
            } else if ph < 0.19 {
                (ph - 0.09) / 0.10
            } else {
                self.blink.phase = -1.0;
                self.blink.next = 2.4 + self.rand(32) as f32;
                if self.blink.double {
                    self.blink.double = false;
                    self.blink.next = 0.18;
                }
                1.0
            };
        }

        // --- idle: gaze drift -------------------------------------------------
        self.gaze.next -= dt;
        if self.gaze.next <= 0.0 {
            self.gaze.tx = ((self.rand(21) - 10.0) / 55.0) as f32; // ±0.18
            self.gaze.ty = ((self.rand(13) - 6.0) / 55.0) as f32; // ±0.11
            self.gaze.next = 1.6 + self.rand(23) as f32;
        }
        Self::ease(&mut self.gaze.x, self.gaze.tx as f32, 2.2, dt);
        Self::ease(&mut self.gaze.y, self.gaze.ty as f32, 2.2, dt);

        // --- idle: occasional head tilt -----------------------------------
        self.tilt_next -= dt;
        if self.tilt_next <= 0.0 {
            self.tilt_target = self.rand(7) as f32 - 3.5;
            self.tilt_next = 5.0 + self.rand(17) as f32;
        }
        Self::ease(&mut self.tilt_z, self.tilt_target, 0.9, dt);

        // --- idle: breath & sway ----------------------------------------------
        let breath =
            (0.5 + 0.5 * (t * 2.0 * std::f32::consts::PI / 3.4 - std::f32::consts::PI / 2.0).sin())
                * rig.breath;
        let sway = (t * 0.5).sin() * 2.0 * rig.sway;

        // --- head drift + spring drive ----------------------------------------
        let head_dx = (self.angle_x / 30.0) * rig.drift * head_rx + sway;
        let head_dy = (self.angle_y / 30.0) * rig.drift * head_ry - breath * 1.5;
        // Acceleration of the head drives the hair (hair_drive defaults to 1).
        let vx = (head_dx - self.prev_head[0]) / dt.max(1e-4);
        let vy = (head_dy - self.prev_head[1]) / dt.max(1e-4);
        let ax = (vx - self.head_vel[0]) / dt.max(1e-4);
        let ay = (vy - self.head_vel[1]) / dt.max(1e-4);
        self.prev_head = [head_dx, head_dy];
        self.head_vel = [vx, vy];
        // Low-pass the acceleration so a single jittery frame cannot throw hair.
        let lp = (1.0 - (-6.0 * dt).exp()).min(1.0);
        self.head_acc[0] += (ax - self.head_acc[0]) * lp;
        self.head_acc[1] += (ay - self.head_acc[1]) * lp;

        let limit = rig.hair_limit * head_rx;
        let wind = rig.wind;
        let wind_x = (t * 1.1).sin() * 6.0 * wind;
        let wind_y = (t * 0.9 + 1.7).sin() * 3.0 * wind;
        let drive = [
            self.head_acc[0] * 0.002 + wind_x,
            self.head_acc[1] * 0.002 + wind_y,
        ];
        let default_chain = [100.0f32, 10.0, 0.03, 50.0, 5.0];
        let fc = rig.hair.front.as_ref().map(|c| c.0).unwrap_or(default_chain);
        let bc = rig.hair.back.as_ref().map(|c| c.0).unwrap_or(default_chain);
        let sc = rig.hair.side.as_ref().map(|c| c.0).unwrap_or(default_chain);
        self.front.step(drive, &fc, dt, limit);
        self.back.step([drive[0] * 1.3, drive[1]], &bc, dt, limit);
        self.side.step([drive[0], drive[1] * 0.6], &sc, dt, limit);

        // --- failure shake (puppet counterpart of the box shake) --------------
        let mut angle_z = self.angle_z + self.tilt_z;
        if matches!(face, Face::DebugFail | Face::Error) {
            angle_z += 2.2 * (t * 42.0).sin();
        }

        // --- assemble ----------------------------------------------------------
        let smile = self.smile;
        let squint = 1.0 - 0.12 * smile;
        RenderPose {
            angle_x: self.angle_x,
            angle_y: self.angle_y,
            angle_z,
            eye_l: (self.eye_open * blink * squint).clamp(0.0, 1.0),
            eye_r: (self.eye_open * blink * squint).clamp(0.0, 1.0),
            eye_ball_x: (self.eye_ball_x + self.gaze.x).clamp(-1.0, 1.0),
            eye_ball_y: (self.eye_ball_y + self.gaze.y).clamp(-1.0, 1.0),
            brow_l: self.brow_l,
            brow_r: self.brow_r,
            mouth_open: self.mouth_open,
            vowel: self.vowel,
            smile,
            blush: self.blush_w,
            expr: self
                .expr_weights
                .iter()
                .filter(|(_, w)| **w > 0.01)
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
            breath,
            sway,
            head_dx,
            head_dy,
            hair_front: [self.front.x2, self.front.y2 * 0.7],
            hair_back: [self.back.x2, self.back.y2 * 0.7],
            hair_side: [self.side.x2, self.side.y2 * 0.7],
        }
    }

    pub fn set_face(&mut self, face: Face) {
        // Track time-since-face for gasp/decay envelopes.
        if self.cur_face != Some(face) {
            self.cur_face = Some(face);
            self.face_since_t = self.t;
        }
        self.face_since = self.t - self.face_since_t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::livliv::model::SpringChain;

    fn sample_rig() -> Rig {
        let mut rig = Rig::default();
        rig.hair.front = Some(SpringChain([140.0, 11.0, 0.022, 70.0, 7.0]));
        rig.hair.back = Some(SpringChain([28.8, 4.26, 0.06, 14.4, 2.71]));
        // Match the serde defaults (`derive(Default)` would zero these).
        rig.drift = 0.3;
        rig.hair_limit = 0.25;
        rig.wind = 1.0;
        rig.breath = 1.0;
        rig.sway = 1.0;
        rig.roll = 0.55;
        rig
    }

    /// Long-run drift check: nothing may grow without bound or go NaN,
    /// no matter how long the avatar lives or how faces churn.
    #[test]
    fn long_run_stays_bounded() {
        let faces = [
            Face::Idle,
            Face::Thinking,
            Face::ToolUse,
            Face::Writing,
            Face::Done,
            Face::Error,
            Face::DebugFail,
        ];
        let mut st = PuppetState::new(42);
        let rig = sample_rig();
        let mut maxes = [0.0f32; 12];
        let mut face = Face::Idle;
        // 8 simulated hours at 60 fps, with face churn every 15 s and
        // occasional worst-case dt spikes.
        let frames: u64 = 8 * 3600 * 60;
        for i in 0..frames {
            if i % 900 == 0 {
                face = faces[((i / 900) % faces.len() as u64) as usize];
                st.set_face(face);
            }
            let dt = if i % 600 == 0 { 0.05 } else { 1.0 / 60.0 };
            let p = st.step(dt, face, &rig, 152.5, 193.0);
            assert!(p.head_dx.is_finite() && p.head_dy.is_finite());
            let vals = [
                p.head_dx.abs(),
                p.head_dy.abs(),
                p.breath.abs(),
                p.sway.abs(),
                p.hair_front[0].abs(),
                p.hair_front[1].abs(),
                p.hair_back[0].abs(),
                p.hair_back[1].abs(),
                p.hair_side[0].abs(),
                p.hair_side[1].abs(),
                p.angle_x.abs(),
                p.angle_z.abs(),
            ];
            for (m, v) in maxes.iter_mut().zip(vals) {
                assert!(v.is_finite(), "frame {i}: non-finite pose value");
                *m = m.max(v);
            }
        }
        println!("maxes after 8h sim: {maxes:?}");
        // Bounds are generous but finite; any of these growing to
        // thousands would be the "puppet slowly zooms in" bug.
        assert!(maxes[0] < 100.0, "head_dx drift: {}", maxes[0]);
        assert!(maxes[1] < 100.0, "head_dy drift: {}", maxes[1]);
        assert!(maxes[2] <= 1.0, "breath: {}", maxes[2]);
        assert!(maxes[3] < 10.0, "sway: {}", maxes[3]);
        for i in 4..=9 {
            assert!(maxes[i] < 100.0, "hair offset drift: {}", maxes[i]);
        }
        assert!(maxes[10] <= 30.0, "angle_x: {}", maxes[10]);
        assert!(maxes[11] < 30.0, "angle_z shake: {}", maxes[11]);
    }

}