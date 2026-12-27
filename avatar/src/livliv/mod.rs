// The puppet: `.livliv` package -> pose state machine -> GPU quads -> frame.
//
// v1 scope (per plan): layers + roles, parallax depth, expression
// cross-fades (show/hide/blush), mouth frames <-> mouthOpen/vowel, hair
// springs, head roll around the head anchor, iris travel clipped to the
// eye box, idle breath/blink/gaze. Deferred: keyforms, soft parts, toggles,
// audio lip-sync, face tracking, chains.
//
// The iris `clip` is approximated by clamping the iris quad to the clipped
// layer's transformed box (real mask compositing would need a second GPU
// pass); the bundled puppets' eyes are small and the travel is a few
// pixels, so the artefact is invisible in practice.

pub mod gpu;
pub mod model;
pub mod pose;

use std::collections::HashMap;
use std::path::Path;

use crate::Face;
use gpu::{Quad, Renderer};
use model::{Layer, Package};
use pose::{PuppetState, RenderPose};

/// Parallax pixels at full yaw/pitch (30 deg) for a layer with depth 1.
const PARALLAX_X: f32 = 18.0;
const PARALLAX_Y: f32 = 8.0;
/// Pixels the brow layer travels at full brow value. Tuned by capture: at 4
/// the strongest poses moved brows ~2px, which reads as still on this art.
const BROW_RISE: f32 = 7.0;

/// One rendered frame. `rgba` rows are padded to `stride` bytes; only the
/// first `w * 4` bytes of each row are image.
pub struct Frame<'a> {
    pub w: u32,
    pub h: u32,
    pub stride: u32,
    pub rgba: &'a [u8],
}

/// One transformed layer ready for the rasteriser.
struct Prep {
    id: String,
    corners: [[f32; 2]; 4],
    alpha: f32,
    texture: String,
    clip: Option<String>,
}

pub struct Puppet {
    pkg: Package,
    state: PuppetState,
    renderer: Renderer,
    /// Texture path -> GPU slot.
    slots: HashMap<String, usize>,
    badge: Option<usize>,
    badge_box: [[f32; 2]; 2],
    canvas: [u32; 2],
    /// Head anchor: cx, cy, rx, ry.
    head: [f32; 4],
    /// Procedural blush: soft pink texture slot + per-cheek boxes, so the
    /// shy face can blush on packs that ship no blush texture of their own.
    cheek_slot: usize,
    cheek_boxes: [[f32; 4]; 2],
}

impl Puppet {
    pub fn load(path: &Path) -> Result<Puppet, String> {
        let pkg = model::load(path)?;
        let [cw, ch] = pkg.model.canvas;
        let mut renderer = Renderer::new(cw, ch).map_err(|e| format!("gpu init: {e}"))?;

        let mut slots: HashMap<String, usize> = HashMap::new();
        for (name, tex) in &pkg.textures {
            let slot = slots.len();
            renderer.upload(slot, tex.w, tex.h, &tex.rgba);
            slots.insert(name.clone(), slot);
        }

        let wm = &pkg.model.meta.watermark;
        let badge = if wm.kind == "livliv" {
            if wm.center {
                eprintln!("[livliv] centred watermark not supported — drawing the corner mark");
            }
            let (bw, bh, rgba, pos) = livliv_badge(cw, ch);
            let slot = slots.len();
            renderer.upload(slot, bw, bh, &rgba);
            Some((slot, pos))
        } else {
            None
        };
        let (badge, badge_box) = match badge {
            Some((slot, pos)) => (Some(slot), pos),
            None => (None, [[0.0; 2]; 2]),
        };

        let head = pkg.model.anchors.head.map_or(
            [cw as f32 / 2.0, ch as f32 / 2.0, cw as f32 / 6.0, ch as f32 / 6.0],
            |h| [h.cx, h.cy, h.rx, h.ry],
        );

        let cheek_slot = slots.len();
        let cheek_rgba = make_blush_tex(96, 64);
        renderer.upload(cheek_slot, 96, 64, &cheek_rgba);
        let cheek_boxes = cheek_boxes_for(&pkg.model, &head);

        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);

        Ok(Puppet {
            pkg,
            state: PuppetState::new(seed),
            renderer,
            slots,
            badge,
            badge_box,
            canvas: [cw, ch],
            head,
            cheek_slot,
            cheek_boxes,
        })
    }

    pub fn model_name(&self) -> &str {
        &self.pkg.model.name
    }

    pub fn canvas_size(&self) -> [u32; 2] {
        self.canvas
    }

    /// Logical (unpadded) frame size the renderer produces.
    pub fn frame_size(&self) -> (u32, u32) {
        self.renderer.logical_size()
    }

    /// Advance one frame and return the rendered pixels.
    pub fn step(&mut self, dt: f32, face: Face) -> Frame<'_> {
        let rig = &self.pkg.model.rig;
        let pose = self.state.step(dt, face, rig, self.head[2], self.head[3]);
        let quads = self.build_quads(&pose);
        // Copy the dims out before `render` takes the mutable borrow.
        let (w, h) = self.renderer.logical_size();
        let stride = self.renderer.frame_stride();
        let rgba = self.renderer.render(&quads);
        if std::env::var_os("CIEL_LIVLIV_DEBUG").is_some() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            if n < 3 || n % 300 == 0 {
                let mut covered = 0usize;
                let mut bb = [u32::MAX, u32::MAX, 0, 0];
                for (i, p) in rgba.chunks(4).enumerate() {
                    if p[3] > 0 {
                        covered += 1;
                        let (px, py) = (i as u32 % (stride / 4), i as u32 / (stride / 4));
                        bb[0] = bb[0].min(px);
                        bb[1] = bb[1].min(py);
                        bb[2] = bb[2].max(px);
                        bb[3] = bb[3].max(py);
                    }
                }
                eprintln!(
                    "[livliv dbg] frame {n}: {}x{} quads={} covered={} bbox={:?}",
                    w,
                    h,
                    quads.len(),
                    covered,
                    bb
                );
                let mut qbb = [f32::MAX, f32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY];
                for q in &quads {
                    for c in [q.tl, q.tr, q.br, q.bl] {
                        qbb[0] = qbb[0].min(c[0]);
                        qbb[1] = qbb[1].min(c[1]);
                        qbb[2] = qbb[2].max(c[0]);
                        qbb[3] = qbb[3].max(c[1]);
                    }
                }
                eprintln!(
                    "[livliv dbg]   quad-canvas-bbox {:?} vs canvas {:?}",
                    qbb, self.canvas
                );
                for q in quads.iter().take(4) {
                    eprintln!(
                        "[livliv dbg]   quad slot={} tl={:?} br={:?} tint={:.2} uv={:?}",
                        q.texture, q.tl, q.br, q.tint, q.uv
                    );
                }
            }
        }
        Frame { w, h, stride, rgba }
    }

    // ------------------------------------------------------------ compositing

    fn build_quads(&self, pose: &RenderPose) -> Vec<Quad> {
        // Pass 1: transform every visible layer, remember boxes for clips.
        let mut preps: Vec<Prep> = Vec::new();
        let mut boxes: HashMap<String, [f32; 4]> = HashMap::new();
        for l in &self.pkg.model.layers {
            if l.texture.is_empty() && l.frames.as_ref().map_or(true, |f| f.is_empty()) {
                continue;
            }
            let alpha = self.layer_alpha(l, pose);
            if alpha <= 0.004 {
                continue;
            }
            let corners = self.transform_layer(l, pose);
            boxes.insert(l.id.clone(), box_of(&corners));
            preps.push(Prep {
                id: l.id.clone(),
                corners,
                alpha,
                texture: self.layer_texture(l, pose).to_string(),
                clip: l.clip.clone(),
            });
        }

        // Pass 2: quads, with clip layers clamped to the clipped box.
        let mut quads = Vec::with_capacity(preps.len());
        // Cheeks draw right after the face base so features and hair stay
        // on top; fall back to the end of the list if there is no face.
        let mut blush_at = None;
        for (i, p) in preps.iter().enumerate() {
            if p.id == "face_base" {
                blush_at = Some(i + 1);
                break;
            }
        }
        for p in preps.iter() {
            let Some(&slot) = self.slots.get(p.texture.as_str()) else {
                continue;
            };
            let mut corners = p.corners;
            let mut uv = [0.0f32, 0.0, 1.0, 1.0];
            if let Some(clip_id) = &p.clip {
                let Some(&[ex0, ey0, ex1, ey1]) = boxes.get(clip_id) else {
                    continue;
                };
                let [x0, y0, x1, y1] = box_of(&corners);
                let (cx0, cy0) = (x0.max(ex0), y0.max(ey0));
                let (cx1, cy1) = (x1.min(ex1), y1.min(ey1));
                if cx1 - cx0 < 0.5 || cy1 - cy0 < 0.5 {
                    continue;
                }
                let (uw, uh) = ((x1 - x0).max(1e-3), (y1 - y0).max(1e-3));
                uv = [
                    (cx0 - x0) / uw,
                    (cy0 - y0) / uh,
                    (cx1 - x0) / uw,
                    (cy1 - y0) / uh,
                ];
                corners = [[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]];
            }
            quads.push(Quad {
                texture: slot,
                tl: corners[0],
                tr: corners[1],
                br: corners[2],
                bl: corners[3],
                uv,
                tint: p.alpha,
            });
        }

        // Procedural blush on the cheeks, following the head like the face
        // layers do (parallax + drift + roll around the head anchor).
        if pose.blush > 0.01 {
            let rig_roll = self.pkg.model.rig.roll;
            let roll = pose.angle_z.to_radians() * rig_roll;
            let (cs, sn) = (roll.cos(), roll.sin());
            let [cx, cy] = [self.head[0], self.head[1]];
            let px = 0.85 * (pose.angle_x / 30.0) * PARALLAX_X;
            let py = -0.85 * (pose.angle_y / 30.0) * PARALLAX_Y;
            let dx = px + pose.head_dx;
            let dy = py + pose.head_dy;
            let tint = (pose.blush * 0.65).clamp(0.0, 1.0);
            let mut blush_quads = Vec::with_capacity(2);
            for [x0, y0, x1, y1] in self.cheek_boxes {
                let pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
                let mut corners = [[0.0f32; 2]; 4];
                for (k, p) in corners.iter_mut().zip(pts) {
                    let (x, y) = (p[0] + dx - cx, p[1] + dy - cy);
                    k[0] = cx + x * cs - y * sn;
                    k[1] = cy + x * sn + y * cs;
                }
                blush_quads.push(Quad {
                    texture: self.cheek_slot,
                    tl: corners[0],
                    tr: corners[1],
                    br: corners[2],
                    bl: corners[3],
                    uv: [0.0, 0.0, 1.0, 1.0],
                    tint,
                });
            }
            let at = blush_at.unwrap_or(quads.len()).min(quads.len());
            for (k, q) in blush_quads.into_iter().enumerate() {
                quads.insert(at + k, q);
            }
        }

        if let Some(slot) = self.badge {
            let [[bx, by], [bw, bh]] = self.badge_box;
            quads.push(Quad {
                texture: slot,
                tl: [bx, by],
                tr: [bx + bw, by],
                br: [bx + bw, by + bh],
                bl: [bx, by + bh],
                uv: [0.0, 0.0, 1.0, 1.0],
                tint: 1.0,
            });
        }
        quads
    }

    /// Group transform: parallax + hair spring + head roll + drift. Body
    /// layers only breathe and sway. Local deformations (eye squash, iris
    /// travel) are applied first, in layer space.
    fn transform_layer(&self, l: &Layer, pose: &RenderPose) -> [[f32; 2]; 4] {
        let role = l.role.as_deref().unwrap_or("");
        let mut c = [
            [l.x, l.y],
            [l.x + l.w, l.y],
            [l.x + l.w, l.y + l.h],
            [l.x, l.y + l.h],
        ];

        match role {
            // Whites and upper lashes squash onto the lid line while the
            // eye closes; the lashes ride down with the upper lid.
            "eye_L" | "eye_R" | "lash_up_L" | "lash_up_R" => {
                let open = if role.ends_with("_L") { pose.eye_l } else { pose.eye_r };
                if let Some(p) = l.pivot {
                    for k in c.iter_mut() {
                        k[1] = p[1] + (k[1] - p[1]) * open;
                    }
                }
            }
            // Iris travels inside the whites by its pixel range.
            "iris_L" | "iris_R" => {
                if let Some(r) = l.range {
                    for k in c.iter_mut() {
                        k[0] += pose.eye_ball_x * r[0];
                        k[1] -= pose.eye_ball_y * r[1];
                    }
                }
            }
            // Brows raise and lower with their pose value (+ = raised).
            "brow_L" | "brow_R" => {
                let b = if role.ends_with("_L") {
                    pose.brow_l
                } else {
                    pose.brow_r
                };
                for k in c.iter_mut() {
                    k[1] -= b * BROW_RISE;
                }
            }
            _ => {}
        }

        if l.group == "body" {
            for k in c.iter_mut() {
                k[1] -= pose.breath * 1.2;
                k[0] += pose.sway * 0.5;
            }
            return c;
        }

        let px = l.depth * (pose.angle_x / 30.0) * PARALLAX_X;
        let py = -l.depth * (pose.angle_y / 30.0) * PARALLAX_Y;
        let (sx, sy) = match l.group.as_str() {
            "hair_front" => (pose.hair_front[0], pose.hair_front[1]),
            "hair_back" => (pose.hair_back[0], pose.hair_back[1]),
            "hair_side" => (pose.hair_side[0], pose.hair_side[1]),
            _ => (0.0, 0.0),
        };
        let dx = px + sx + pose.head_dx;
        let dy = py + sy + pose.head_dy;

        let roll = pose.angle_z.to_radians() * self.pkg.model.rig.roll;
        let (cs, sn) = (roll.cos(), roll.sin());
        let [cx, cy] = [self.head[0], self.head[1]];
        for k in c.iter_mut() {
            let (x, y) = (k[0] + dx - cx, k[1] + dy - cy);
            k[0] = cx + x * cs - y * sn;
            k[1] = cy + x * sn + y * cs;
        }
        c
    }

    /// Per-layer opacity: role (lids/iris), expression weight, neutral-brow
    /// fade for redrawn brows, and the show/hide/blush expression maps.
    fn layer_alpha(&self, l: &Layer, pose: &RenderPose) -> f32 {
        let role = l.role.as_deref().unwrap_or("");
        let mut a = match role {
            // Squared so the closed-eye art stays out of the crossfade: a
            // linear fade ghosts over the open eye whenever the lid holds
            // between open and shut.
            "lid_L" => {
                let cl = 1.0 - pose.eye_l;
                cl * cl
            }
            "lid_R" => {
                let cl = 1.0 - pose.eye_r;
                cl * cl
            }
            "iris_L" => pose.eye_l,
            "iris_R" => pose.eye_r,
            // The lid crease belongs to the open eye; it must not linger
            // over the closed-eye art mid-blink.
            "crease_L" => pose.eye_l,
            "crease_R" => pose.eye_r,
            _ => 1.0,
        };

        if let Some(eid) = &l.expression {
            a *= pose.expr.get(eid.as_str()).copied().unwrap_or(0.0);
        } else if l.id == "brows" {
            // The neutral brows fade while any expression redraws them.
            let mut m = 0.0f32;
            for bl in &self.pkg.model.layers {
                if bl.brows.as_deref() == Some("redrawn") {
                    if let Some(eid) = &bl.expression {
                        m = m.max(pose.expr.get(eid.as_str()).copied().unwrap_or(0.0));
                    }
                }
            }
            a *= (1.0 - m).clamp(0.0, 1.0);
        }

        if let Some(map) = &l.show {
            if !map.is_empty() {
                // Shown only while a mapped expression is active.
                let mut vis = 0.0f32;
                for (id, w) in &pose.expr {
                    if let Some(s) = map.get(id.as_str()) {
                        vis = vis.max(s * w);
                    }
                }
                a *= vis;
            }
        }
        if let Some(map) = &l.hide {
            let mut h = 0.0f32;
            for (id, w) in &pose.expr {
                if let Some(s) = map.get(id.as_str()) {
                    h += s * w;
                }
            }
            a *= (1.0 - h).clamp(0.0, 1.0);
        }
        if let Some(map) = &l.blush {
            let mut b = 0.0f32;
            for (id, w) in &pose.expr {
                if let Some(s) = map.get(id.as_str()) {
                    b += s * w;
                }
            }
            a *= b.clamp(0.0, 1.0);
        }
        a.clamp(0.0, 1.0)
    }

    /// Texture for this layer right now: mouth frame pick, expression talk
    /// swap, or the base texture.
    fn layer_texture<'a>(&self, l: &'a Layer, pose: &RenderPose) -> &'a str {
        if let Some(frames) = &l.frames {
            if !frames.is_empty() {
                let viseme = if pose.vowel <= -0.45 {
                    "round"
                } else if pose.vowel >= 0.45 {
                    "wide"
                } else if pose.mouth_open < 0.15 {
                    "closed"
                } else if pose.mouth_open < 0.45 {
                    "half"
                } else {
                    "open"
                };
                let n = frames.len();
                let idx = l
                    .visemes
                    .as_ref()
                    .and_then(|vs| vs.iter().position(|v| v == viseme))
                    .unwrap_or_else(|| {
                        ((pose.mouth_open * (n - 1) as f32).round() as usize).min(n - 1)
                    });
                return &frames[idx];
            }
        }
        if l.expression.is_some() && pose.mouth_open > 0.06 {
            if let Some(t) = &l.talk {
                return t;
            }
        }
        &l.texture
    }
}

/// Soft pink ellipse with a quadratic alpha falloff, premultiplied.
fn make_blush_tex(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
            let ny = (y as f32 + 0.5) / h as f32 * 2.0 - 1.0;
            let d2 = nx * nx + ny * ny;
            if d2 >= 1.0 {
                continue;
            }
            let a = (1.0 - d2).powi(2) * 220.0;
            let f = a / 255.0;
            let o = ((y * w + x) * 4) as usize;
            // Premultiplied warm pink (255, 138, 165).
            rgba[o..o + 4].copy_from_slice(&[
                (255.0 * f) as u8,
                (138.0 * f) as u8,
                (165.0 * f) as u8,
                a as u8,
            ]);
        }
    }
    rgba
}

/// Cheek quads derived from the eye layers: just below and slightly outside
/// each eye. Packs without usable eye roles fall back to head-anchor
/// proportions.
fn cheek_boxes_for(model: &model::Model, head: &[f32; 4]) -> [[f32; 4]; 2] {
    let cw = model.canvas[0] as f32;
    let mut sides: Vec<(f32, f32, f32, f32)> = Vec::new();
    for l in &model.layers {
        let role = l.role.as_deref().unwrap_or("");
        if role == "eye_L" || role == "eye_R" {
            let (cx, cy) = (l.x + l.w / 2.0, l.y + l.h / 2.0);
            let sign = if cx < cw / 2.0 { -1.0 } else { 1.0 };
            sides.push((cx + sign * 0.7 * l.w, cy + 1.1 * l.h, 0.95 * l.w, 0.42 * l.h));
        }
    }
    if sides.len() == 2 {
        let [a, b] = [sides[0], sides[1]];
        return [
            [a.0 - a.2, a.1 - a.3, a.0 + a.2, a.1 + a.3],
            [b.0 - b.2, b.1 - b.3, b.0 + b.2, b.1 + b.3],
        ];
    }
    let (cx, cy, rx, ry) = (head[0], head[1], head[2], head[3]);
    [
        [cx - 0.9 * rx, cy + 0.15 * ry, cx - 0.1 * rx, cy + 0.55 * ry],
        [cx + 0.1 * rx, cy + 0.15 * ry, cx + 0.9 * rx, cy + 0.55 * ry],
    ]
}

fn box_of(c: &[[f32; 2]; 4]) -> [f32; 4] {
    let mut b = [f32::MAX, f32::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for p in c {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    b
}

/// The LivLiv corner mark the package asks for: "LivLiv" in a tiny 5x7
/// pixel font, white at ~78% alpha, bottom-right of the canvas.
fn livliv_badge(cw: u32, ch: u32) -> (u32, u32, Vec<u8>, [[f32; 2]; 2]) {
    const SCALE: u32 = 2;
    const GAP: u32 = 2;
    const GLYPHS: [(&str, [&str; 7]); 3] = [
        (
            "L",
            [
                "10000", "10000", "10000", "10000", "10000", "10000", "11111",
            ],
        ),
        (
            "i",
            [
                "01000", "00000", "01000", "01000", "01000", "01000", "01000",
            ],
        ),
        (
            "v",
            [
                "10001", "10001", "10001", "10001", "01010", "01010", "00100",
            ],
        ),
    ];
    let text = "LivLiv";
    let gw = 5 * SCALE;
    let gh = 7 * SCALE;
    let w = text.len() as u32 * (gw + GAP) - GAP;
    let h = gh;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for (gi, ch) in text.chars().enumerate() {
        let rows = match ch {
            'L' => GLYPHS[0].1,
            'i' => GLYPHS[1].1,
            'v' => GLYPHS[2].1,
            _ => continue,
        };
        let ox = gi as u32 * (gw + GAP);
        for (ry, row) in rows.iter().enumerate() {
            for (rx, bit) in row.chars().enumerate() {
                if bit != '1' {
                    continue;
                }
                for dy in 0..SCALE {
                    for dx in 0..SCALE {
                        let px = ox + rx as u32 * SCALE + dx;
                        let py = ry as u32 * SCALE + dy;
                        let o = ((py * w + px) * 4) as usize;
                        // Premultiplied white, alpha 200.
                        rgba[o..o + 4].copy_from_slice(&[200, 200, 200, 200]);
                    }
                }
            }
        }
    }
    let margin = 16.0f32;
    let pos = [
        [cw as f32 - w as f32 - margin, ch as f32 - h as f32 - margin],
        [w as f32, h as f32],
    ];
    (w, h, rgba, pos)
}