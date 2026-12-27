//! LangCore rig.json -> `.livliv` v4 package converter.
//!
//! Reads a LangCore character pack (`rig.json` + `parts/*.png`) and writes a
//! LivLiv model package (`model.json` + `textures/*.png`). Parts map
//! one-to-one to layers, resized to their rig bounds with opacity baked into
//! alpha; the six `mouth_*` parts are composited into a single layer with
//! viseme frames, because the player drives the mouth from `mouth_open` /
//! `vowel` instead of per-part visibility.
//!
//! Usage:
//!   langcore2livliv <pack-dir> [out.livliv]
//!   langcore2livliv batch <characters-dir> <out-dir>

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use image::{imageops, RgbaImage};
use imageops::FilterType;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

const VISEMES: [&str; 5] = ["closed", "half", "open", "round", "wide"];

// ---------------------------------------------------------------- rig.json

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Bounds {
    #[serde(default)]
    x: f64,
    #[serde(default)]
    y: f64,
    #[serde(default)]
    w: f64,
    #[serde(default)]
    h: f64,
}

impl Default for Bounds {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, w: 0.0, h: 0.0 }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Part {
    id: String,
    #[serde(default)]
    group: String,
    #[serde(default)]
    z_index: f64,
    #[serde(default)]
    src: String,
    #[serde(default)]
    bounds: Bounds,
    #[serde(default = "yes")]
    visible: bool,
    #[serde(default = "one")]
    opacity: f64,
    #[serde(default)]
    clip_by: Option<String>,
    /// LangCore-only metadata; the renderer derives roles from part ids.
    #[serde(default)]
    #[allow(dead_code)]
    role: Option<String>,
}

fn yes() -> bool {
    true
}
fn one() -> f64 {
    1.0
}

fn val_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key)?.as_f64()
}

fn val_arr2(v: &Value, key: &str) -> Option<[f64; 2]> {
    let a = v.get(key)?.as_array()?;
    if a.len() < 2 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?])
}

// ---------------------------------------------------------------- image

/// Resize in premultiplied space: straight-alpha RGBA downscales grow dark
/// fringes, premultiplied ones do not.
fn resize_premult(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    let (w0, h0) = img.dimensions();
    if (w0, h0) == (w, h) || w == 0 || h == 0 {
        return img.clone();
    }
    let mut prem: Vec<u8> = Vec::with_capacity((w0 * h0 * 4) as usize);
    for p in img.pixels() {
        let a = p[3] as u32;
        prem.extend_from_slice(&[
            (p[0] as u32 * a / 255) as u8,
            (p[1] as u32 * a / 255) as u8,
            (p[2] as u32 * a / 255) as u8,
            p[3],
        ]);
    }
    let prem_img = RgbaImage::from_raw(w0, h0, prem).expect("buffer size matches dims");
    let out = imageops::resize(&prem_img, w, h, FilterType::Lanczos3);
    let mut out = out;
    for p in out.pixels_mut() {
        let a = p[3] as u32;
        if a == 0 || a == 255 {
            continue;
        }
        p[0] = ((p[0] as u32 * 255) / a).min(255) as u8;
        p[1] = ((p[1] as u32 * 255) / a).min(255) as u8;
        p[2] = ((p[2] as u32 * 255) / a).min(255) as u8;
    }
    out
}

fn bake_opacity(img: &mut RgbaImage, opacity: f64) {
    if (opacity - 1.0).abs() < f64::EPSILON {
        return;
    }
    for p in img.pixels_mut() {
        p[3] = ((p[3] as f64 * opacity).round().clamp(0.0, 255.0)) as u8;
    }
}

/// Source-over composite of `src` onto `dst` at pixel offset (ox, oy).
fn composite_over(dst: &mut RgbaImage, src: &RgbaImage, ox: i32, oy: i32) {
    let (dw, dh) = dst.dimensions();
    for sy in 0..src.height() {
        for sx in 0..src.width() {
            let dx = ox + sx as i32;
            let dy = oy + sy as i32;
            if dx < 0 || dy < 0 || dx >= dw as i32 || dy >= dh as i32 {
                continue;
            }
            let s = src.get_pixel(sx, sy);
            let sa = s[3] as f32 / 255.0;
            if sa <= 0.0 {
                continue;
            }
            let d = dst.get_pixel_mut(dx as u32, dy as u32);
            let da = d[3] as f32 / 255.0;
            let out_a = sa + da * (1.0 - sa);
            if out_a <= 0.0 {
                *d = image::Rgba([0, 0, 0, 0]);
                continue;
            }
            for c in 0..3 {
                let sc = s[c] as f32 / 255.0;
                let dc = d[c] as f32 / 255.0;
                d[c] = ((sc * sa + dc * da * (1.0 - sa)) / out_a * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            d[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn save_png(img: &RgbaImage) -> Vec<u8> {
    let mut buf = Vec::new();
    image::DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("png encode");
    buf
}

// ---------------------------------------------------------------- mapping

/// LangCore part group -> one of the six renderer groups.
fn livliv_group(part_group: &str, id: &str) -> String {
    match part_group {
        "hair" => {
            if id.contains("bangs") || id.contains("front") {
                "hair_front".into()
            } else if id.contains("side") {
                "hair_side".into()
            } else if id.contains("back") {
                "hair_back".into()
            } else {
                "hair_inner".into()
            }
        }
        "body" => "body".into(),
        _ => {
            if part_group == "accessory" && (id.contains("tail") || id.contains("skirt")) {
                "body".into()
            } else {
                "head".into()
            }
        }
    }
}

fn hair_depth(group: &str) -> f32 {
    match group {
        "hair_front" => 0.15,
        "hair_side" => 0.06,
        "hair_back" => -0.35,
        _ => 0.0,
    }
}

/// Brow part -> renderer role. Brows animate independently (raise/lower),
/// so they need a role of their own instead of riding the static head.
fn brow_role(id: &str) -> Option<&'static str> {
    if id == "brow_L" || id.starts_with("brow_L_") {
        Some("brow_L")
    } else if id == "brow_R" || id.starts_with("brow_R_") {
        Some("brow_R")
    } else {
        None
    }
}

/// Eye sub-part -> renderer role. Returns (role, side) for the eye roles the
/// player animates (sclera squash, lid fade, iris travel).
fn eye_role(id: &str) -> Option<(&'static str, &'static str)> {
    let (side, rest) = if let Some(r) = id.strip_prefix("eye_L") {
        ("L", r)
    } else if let Some(r) = id.strip_prefix("eye_R") {
        ("R", r)
    } else {
        return None;
    };
    let role = if rest.starts_with("_sclera") {
        format!("eye_{side}")
    } else if rest.starts_with("_closed") {
        format!("lid_{side}")
    } else if rest.starts_with("_iris")
        || rest.starts_with("_highlight")
        || rest.starts_with("_starry")
    {
        format!("iris_{side}")
    } else if rest.starts_with("_lashes_upper") {
        format!("lash_up_{side}")
    } else if rest.starts_with("_creas") {
        format!("crease_{side}")
    } else {
        return None;
    };
    Some((Box::leak(role.into_boxed_str()), side))
}

/// Which mouth sub-parts make up each viseme frame, bottom to top.
fn viseme_parts(viseme: &str) -> Vec<&'static str> {
    match viseme {
        "closed" => vec!["closed"],
        "half" => vec!["cavity", "lip"],
        "round" => vec!["cavity", "pout"],
        // "open" and "wide" show the inside of the mouth plus the lip ring.
        _ => vec!["cavity", "tongue", "teeth", "lip"],
    }
}

fn find_mouth_part<'a, 'b>(parts: &'b [&'a Part], needle: &str) -> Option<&'a Part> {
    parts.iter().copied().find(|p| p.id.contains(needle))
}

/// LangCore physics chain -> renderer SpringChain `[k1, c1, gain, k2, c2]`.
/// LangCore damping/stiffness are in the same units as the player's tuned
/// chains; reaction scales how far the drive pushes (~0.02..0.06 in practice).
fn chain_spring(nodes: &[Value]) -> Option<[f32; 5]> {
    let n0 = nodes.first()?;
    let g = |n: &Value, k: &str| n.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let (s0, d0, r0) = (g(n0, "stiffness"), g(n0, "damping"), g(n0, "reaction"));
    let gain = (r0 * 0.05).clamp(0.0, 1.0);
    Some(match nodes.get(1) {
        Some(n1) => [s0, d0, gain, g(n1, "stiffness"), g(n1, "damping")],
        // Single node: synthesise a laggier second stage, otherwise the tip
        // spring has nothing to pull it and the hair stays frozen.
        None => [s0, d0, gain, s0 * 0.5, d0 * 0.65],
    })
}

// ---------------------------------------------------------------- layers

struct LayerSpec {
    z: f64,
    id: String,
    group: String,
    role: Option<String>,
    depth: f32,
    pivot: Option<[f32; 2]>,
    clip: Option<String>,
    range: Option<[f32; 2]>,
    frames: Option<Vec<String>>,
    visemes: Option<Vec<String>>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    /// Empty = composite-only layer (mouth frames).
    texture: String,
}

fn layer_json(l: &LayerSpec) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("id".into(), json!(l.id));
    if !l.texture.is_empty() {
        m.insert("texture".into(), json!(l.texture));
    }
    m.insert("x".into(), json!(l.x));
    m.insert("y".into(), json!(l.y));
    m.insert("w".into(), json!(l.w));
    m.insert("h".into(), json!(l.h));
    m.insert("group".into(), json!(l.group));
    if let Some(r) = &l.role {
        m.insert("role".into(), json!(r));
    }
    m.insert("depth".into(), json!(l.depth));
    if let Some(p) = l.pivot {
        m.insert("pivot".into(), json!(p));
    }
    if let Some(c) = &l.clip {
        m.insert("clip".into(), json!(c));
    }
    if let Some(r) = l.range {
        m.insert("range".into(), json!(r));
    }
    if let Some(f) = &l.frames {
        m.insert("frames".into(), json!(f));
    }
    if let Some(v) = &l.visemes {
        m.insert("visemes".into(), json!(v));
    }
    m
}

fn resolve_src(pack_dir: &Path, src: &str) -> Option<PathBuf> {
    let stripped = src.trim_start_matches("./");
    let mut dir = pack_dir.to_path_buf();
    for _ in 0..4 {
        let cand = dir.join(stripped);
        if cand.exists() {
            return Some(cand);
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

// ---------------------------------------------------------------- convert

struct Summary {
    parts: usize,
    layers: usize,
    textures: usize,
    canvas: [u32; 2],
}

/// License metadata for the output package, following the source pack's
/// `LICENSE.md` (LangCore's dual-scope model): a declared CC license wins,
/// otherwise the pack stays under its creator's own terms.
fn license_meta(pack_dir: &Path) -> Value {
    const CC_URLS: [&str; 4] = [
        "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        "https://creativecommons.org/licenses/by-nc/4.0/",
        "https://creativecommons.org/licenses/by/4.0/",
    ];
    let doc = match std::fs::read_to_string(pack_dir.join("LICENSE.md")) {
        Ok(d) => d,
        Err(_) => return json!({"id": "", "url": ""}),
    };
    for url in CC_URLS {
        if doc.contains(url) {
            let id = format!(
                "CC-{}",
                url.trim_end_matches('/')
                    .rsplit_once("/licenses/")
                    .map(|(_, s)| s.replace('/', "-"))
                    .unwrap_or_default()
                    .to_ascii_uppercase()
            );
            return json!({
                "id": id,
                "url": url,
                "text": format!("{id}: see CREDITS.md beside the characters."),
            });
        }
    }
    if doc.contains("CC BY-NC") {
        // Declared without a version (e.g. MiMo's author declaration).
        return json!({
            "id": "CC-BY-NC",
            "url": "https://creativecommons.org/licenses/by-nc/4.0/",
            "text": "CC BY-NC (version unspecified): see CREDITS.md beside the characters.",
        });
    }
    json!({
        "id": "AUTHOR-TERMS",
        "url": "",
        "text": "Author sharing statement (personal, non-commercial, with credit): see CREDITS.md beside the characters.",
    })
}

fn convert(pack_dir: &Path, out_path: &Path) -> Result<Summary, String> {
    let rig_path = pack_dir.join("rig.json");
    let text = std::fs::read_to_string(&rig_path)
        .map_err(|e| format!("read {}: {e}", rig_path.display()))?;
    let rig: Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", rig_path.display()))?;

    let parts_value = rig.get("parts").and_then(|v| v.as_array()).ok_or("rig.json: no parts")?;
    let parts: Vec<Part> = serde_json::from_value(Value::Array(parts_value.clone()))
        .map_err(|e| format!("rig.json parts: {e}"))?;
    let visible: Vec<&Part> = parts.iter().filter(|p| p.visible).collect();

    let cw = val_f64(&rig, "canvasWidth").ok_or("rig.json: no canvasWidth")? as u32;
    let ch = val_f64(&rig, "canvasHeight").ok_or("rig.json: no canvasHeight")? as u32;
    let model_name = rig
        .get("modelName")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            pack_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unnamed".into())
        });

    let head_pivot = val_arr2(&rig, "headPivot").unwrap_or([cw as f64 / 2.0, ch as f64 / 2.0]);
    let neck_y = val_arr2(&rig, "neckPivot").map(|p| p[1]);
    let eye_l = val_arr2(&rig, "eyeLCenter");
    let eye_r = val_arr2(&rig, "eyeRCenter");

    // Mouth parts are composited, not layered individually.
    let mouth: Vec<&Part> = visible.iter().copied().filter(|p| p.id.starts_with("mouth")).collect();
    let plain: Vec<&Part> = visible.iter().copied().filter(|p| !p.id.starts_with("mouth")).collect();

    let mut textures: Vec<(String, RgbaImage)> = Vec::new();
    let mut specs: Vec<LayerSpec> = Vec::new();

    for p in &plain {
        if p.bounds.w <= 0.0 || p.bounds.h <= 0.0 {
            eprintln!("[convert] skip {}: empty bounds", p.id);
            continue;
        }
        let src = resolve_src(pack_dir, &p.src)
            .ok_or_else(|| format!("part {}: src not found: {}", p.id, p.src))?;
        let mut img = image::open(&src)
            .map_err(|e| format!("open {}: {e}", src.display()))?
            .to_rgba8();
        let (bw, bh) = (p.bounds.w.round() as u32, p.bounds.h.round() as u32);
        // Keep the source resolution: the renderer samples the whole texture
        // into the bbox quad, and the 2× supersampled target only stays sharp
        // under zoom when the texels are there. Downsampling to bbox size
        // threw away 1.9–3× of the source detail.
        bake_opacity(&mut img, p.opacity);

        let group = livliv_group(&p.group, &p.id);
        let depth = hair_depth(&group);
        let (role, pivot, range) = match eye_role(&p.id) {
            Some((role, side)) => {
                // Sclera and upper lashes fold down onto the lower-lid line
                // while blinking: pivot at the part's bottom edge. A centre
                // pivot (the rig eye centres) left half the white visible
                // mid-blink.
                let pivot = if role.starts_with("eye_") || role.starts_with("lash_up") {
                    Some([
                        p.bounds.x as f32 + bw as f32 / 2.0,
                        p.bounds.y as f32 + bh as f32,
                    ])
                } else {
                    (if side == "L" { eye_l } else { eye_r })
                        .map(|c| [c[0] as f32, c[1] as f32])
                };
                let role = role.to_string();
                let range = if role.starts_with("iris") {
                    Some([8.0f32, 5.0])
                } else {
                    None
                };
                (Some(role), pivot, range)
            }
            None => match brow_role(&p.id) {
                Some(r) => (Some(r.to_string()), None, None),
                None => (None, None, None),
            },
        };
        // clipBy references a layer id; mouth clips are handled by compositing.
        let clip = p.clip_by.clone().filter(|c| !c.starts_with("mouth"));

        textures.push((format!("textures/{}.png", p.id), img));
        specs.push(LayerSpec {
            z: p.z_index,
            id: p.id.clone(),
            group,
            role,
            depth,
            pivot,
            clip,
            range,
            frames: None,
            visemes: None,
            x: p.bounds.x as f32,
            y: p.bounds.y as f32,
            w: bw as f32,
            h: bh as f32,
            texture: format!("textures/{}.png", p.id),
        });
    }

    if !mouth.is_empty() {
        let (mut x0, mut y0) = (f64::MAX, f64::MAX);
        let (mut x1, mut y1) = (f64::MIN, f64::MIN);
        for p in &mouth {
            x0 = x0.min(p.bounds.x);
            y0 = y0.min(p.bounds.y);
            x1 = x1.max(p.bounds.x + p.bounds.w);
            y1 = y1.max(p.bounds.y + p.bounds.h);
        }
        // Mouth frames composite at 2× the rig scale so the viseme art keeps
        // source detail when the puppet is zoomed in.
        const MOUTH_SS: u32 = 2;
        let (uw, uh) = ((x1 - x0).round() as u32 * MOUTH_SS, (y1 - y0).round() as u32 * MOUTH_SS);
        if uw == 0 || uh == 0 {
            return Err("mouth parts have empty union bounds".into());
        }
        let mut frames = Vec::new();
        for viseme in VISEMES {
            let mut canvas = RgbaImage::new(uw, uh);
            let mut used = Vec::new();
            for needle in viseme_parts(viseme) {
                let Some(p) = find_mouth_part(&mouth, needle) else {
                    continue;
                };
                let src = resolve_src(pack_dir, &p.src)
                    .ok_or_else(|| format!("part {}: src not found: {}", p.id, p.src))?;
                let img = image::open(&src)
                    .map_err(|e| format!("open {}: {e}", src.display()))?
                    .to_rgba8();
                let bw = (p.bounds.w.round() as u32).max(1) * MOUTH_SS;
                let bh = (p.bounds.h.round() as u32).max(1) * MOUTH_SS;
                let mut img = resize_premult(&img, bw, bh);
                bake_opacity(&mut img, p.opacity);
                let ox = (p.bounds.x - x0).round() as i32 * MOUTH_SS as i32;
                let oy = (p.bounds.y - y0).round() as i32 * MOUTH_SS as i32;
                composite_over(&mut canvas, &img, ox, oy);
                used.push(p.id.clone());
            }
            if used.is_empty() {
                eprintln!("[convert] viseme '{viseme}': no parts, skipping frame");
                continue;
            }
            let name = format!("textures/mouth_{viseme}.png");
            textures.push((name.clone(), canvas));
            frames.push(name);
            eprintln!("[convert] mouth '{viseme}': {}", used.join(" + "));
        }
        if !frames.is_empty() {
            // The mouth rides at the cavity's depth in the part order.
            let z = find_mouth_part(&mouth, "cavity")
                .or_else(|| mouth.first().copied())
                .map(|p| p.z_index)
                .unwrap_or(0.0);
            specs.push(LayerSpec {
                z,
                id: "mouth".into(),
                group: "head".into(),
                role: Some("mouth".into()),
                depth: 0.0,
                pivot: None,
                clip: None,
                range: None,
                visemes: Some(VISEMES.iter().map(|s| s.to_string()).collect()),
                frames: Some(frames),
                x: x0 as f32,
                y: y0 as f32,
                // Frame textures carry MOUTH_SS× texels; the rig rect stays
                // at union size so the viseme art draws at source scale.
                w: (x1 - x0).round() as f32,
                h: (y1 - y0).round() as f32,
                texture: String::new(),
            });
        }
    }

    specs.sort_by(|a, b| a.z.partial_cmp(&b.z).unwrap_or(std::cmp::Ordering::Equal));

    // Head anchor: the face bounds give the roll pivot and radii.
    let face = plain.iter().find(|p| p.id.contains("face"));
    let (rx, ry) = match face {
        Some(f) => (f.bounds.w as f32, f.bounds.h as f32 * 1.15),
        None => (cw as f32 / 6.0, ch as f32 / 6.0),
    };

    // Hair springs from the LangCore physics chains.
    let mut chains: HashMap<&str, [f32; 5]> = HashMap::new();
    if let Some(list) = rig
        .get("physics")
        .and_then(|p| p.get("chains"))
        .and_then(|c| c.as_array())
    {
        for c in list {
            let Some(id) = c.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(nodes) = c.get("nodes").and_then(|v| v.as_array()) else {
                continue;
            };
            let key = match id {
                "hair_front" => "front",
                "hair_back" => "back",
                "hair_side" => "side",
                _ => continue,
            };
            if let Some(s) = chain_spring(nodes) {
                chains.insert(key, s);
            }
        }
    }
    let chain = |key: &str| {
        chains
            .get(key)
            .map(|c| json!(c))
            .unwrap_or(Value::Null)
    };

    let model = json!({
        "format": "livliv-model",
        "version": 4,
        "name": model_name,
        "meta": {
            "watermark": {"kind": "none", "center": false, "text": ""},
            "license": license_meta(pack_dir),
        },
        "requires": [],
        "canvas": [cw, ch],
        "rig": {
            "yaw": 0.5,
            "pitch": 0.35,
            "roll": 0.5,
            "bulge": 0.0,
            "drift": 0.3,
            "hair": {"front": chain("front"), "back": chain("back"), "side": chain("side")},
            "hair_limit": 0.25,
            "wind": 1.0,
            "breath": 1.0,
            "sway": 1.0,
            "brow": 0.0,
            "body": {"yaw": 0.45, "roll": 0.3, "breath": 1.2},
            "neck": {"twist": 0.0, "reach": 0.0},
            "jaw": 0.0,
        },
        "anchors": {
            "head": {
                "cx": head_pivot[0],
                "cy": head_pivot[1],
                "rx": rx,
                "ry": ry,
            },
            "neck_y": neck_y,
        },
        "layers": specs.iter().map(layer_json).collect::<Vec<_>>(),
    });

    let model_bytes = serde_json::to_vec_pretty(&model).expect("model json");

    let file = File::create(out_path).map_err(|e| format!("create out: {e}"))?;
    let mut zw = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();
    zw.start_file("model.json", opts)
        .map_err(|e| format!("zip model.json: {e}"))?;
    zw.write_all(&model_bytes)
        .map_err(|e| format!("write model.json: {e}"))?;
    for (name, img) in &textures {
        zw.start_file(name, opts).map_err(|e| format!("zip {name}: {e}"))?;
        zw.write_all(&save_png(img))
            .map_err(|e| format!("write {name}: {e}"))?;
    }
    zw.finish().map_err(|e| format!("zip finish: {e}"))?;

    let summary = Summary {
        parts: parts.len(),
        layers: specs.len(),
        textures: textures.len(),
        canvas: [cw, ch],
    };
    validate(out_path)?;
    Ok(summary)
}

/// Re-read the written package and repeat the player's hard checks, so a
/// broken conversion fails here instead of at avatar start-up.
fn validate(path: &Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("reopen: {e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("zip open: {e}"))?;
    let mut model_json: Option<String> = None;
    let mut names = std::collections::HashSet::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| format!("entry {i}: {e}"))?;
        let name = entry.name().unwrap_or_default().to_string();
        names.insert(name.clone());
        if name == "model.json" {
            let mut buf = String::new();
            entry.read_to_string(&mut buf).map_err(|e| format!("read: {e}"))?;
            model_json = Some(buf);
        }
    }
    let json = model_json.ok_or("model.json missing")?;
    let model: Value = serde_json::from_str(&json).map_err(|e| format!("model.json: {e}"))?;
    if model["format"].as_str() != Some("livliv-model") {
        return Err("format != livliv-model".into());
    }
    if model["version"].as_u64() != Some(4) {
        return Err("version != 4".into());
    }
    let canvas = model["canvas"].as_array().ok_or("canvas missing")?;
    if canvas.len() != 2
        || canvas[0].as_u64().map_or(true, |v| v < 16 || v > 8192)
        || canvas[1].as_u64().map_or(true, |v| v < 16 || v > 8192)
    {
        return Err("canvas out of range".into());
    }
    const GROUPS: [&str; 6] = [
        "head", "body", "hair_back", "hair_side", "hair_front", "hair_inner",
    ];
    let layers = model["layers"].as_array().ok_or("layers missing")?;
    for l in layers {
        let group = l["group"].as_str().unwrap_or_default();
        if !GROUPS.contains(&group) {
            return Err(format!("layer {} has unknown group {group}", l["id"]));
        }
        let mut refs: Vec<&str> = Vec::new();
        if let Some(t) = l["texture"].as_str() {
            if !t.is_empty() {
                refs.push(t);
            }
        }
        if let Some(fr) = l["frames"].as_array() {
            for f in fr {
                if let Some(s) = f.as_str() {
                    refs.push(s);
                }
            }
        }
        for r in refs {
            if !names.contains(r) {
                return Err(format!("layer {} references missing texture {r}", l["id"]));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- main

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let result = match args.get(1).map(|s| s.as_str()) {
        None | Some("-h") | Some("--help") => {
            eprintln!("usage: langcore2livliv <pack-dir> [out.livliv]");
            eprintln!("       langcore2livliv batch <characters-dir> <out-dir>");
            std::process::exit(2);
        }
        Some("batch") => {
            let chars = args.get(2).map(|s| PathBuf::from(s));
            let out_dir = args.get(3).map(|s| PathBuf::from(s));
            let (Some(chars), Some(out_dir)) = (chars, out_dir) else {
                eprintln!("batch: need <characters-dir> <out-dir>");
                std::process::exit(2);
            };
            batch(&chars, &out_dir)
        }
        Some(pack) => {
            let pack_dir = PathBuf::from(pack);
            let out = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
                let name = pack_dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "unnamed".into());
                PathBuf::from(format!("{name}.livliv"))
            });
            single(&pack_dir, &out)
        }
    };
    if let Err(e) = result {
        eprintln!("langcore2livliv: {e}");
        std::process::exit(1);
    }
}

fn single(pack_dir: &Path, out: &Path) -> Result<(), String> {
    let name = pack_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let s = convert(pack_dir, out)?;
    println!(
        "[convert] {name}: {} parts -> {} layers, {} textures, canvas {}x{} -> {}",
        s.parts,
        s.layers,
        s.textures,
        s.canvas[0],
        s.canvas[1],
        out.display()
    );
    Ok(())
}

fn batch(chars_dir: &Path, out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let mut packs: Vec<PathBuf> = std::fs::read_dir(chars_dir)
        .map_err(|e| format!("read {}: {e}", chars_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("rig.json").exists())
        .collect();
    packs.sort();
    if packs.is_empty() {
        return Err(format!("no packs with rig.json in {}", chars_dir.display()));
    }
    let mut failures = 0;
    for pack in &packs {
        let name = pack
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let out = out_dir.join(format!("{name}.livliv"));
        match convert(pack, &out) {
            Ok(s) => println!(
                "[convert] {name}: {} parts -> {} layers, {} textures -> {}",
                s.parts,
                s.layers,
                s.textures,
                out.display()
            ),
            Err(e) => {
                eprintln!("[convert] {name}: FAILED: {e}");
                failures += 1;
            }
        }
    }
    println!(
        "[convert] batch done: {}/{} packs ok",
        packs.len() - failures,
        packs.len()
    );
    if failures > 0 {
        Err(format!("{failures} pack(s) failed"))?;
    }
    Ok(())
}