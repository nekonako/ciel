// LivLiv model package reader: `.livliv` is a plain PKWARE ZIP holding a
// `model.json` (schema v4) plus `textures/*.webp`. Tolerant per project rule
// (unknown fields skipped), strict where the spec demands it (major version,
// unknown layer groups, `requires` we cannot honour, path traversal).

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use serde::Deserialize;

const MAX_ENTRIES: usize = 2048;
const MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;

const GROUPS: [&str; 6] = [
    "head",
    "body",
    "hair_back",
    "hair_side",
    "hair_front",
    "hair_inner",
];

fn one() -> f32 {
    1.0
}
fn quarter() -> f32 {
    0.25
}
fn drift_def() -> f32 {
    0.3
}

#[derive(Deserialize, Debug, Default)]
pub struct License {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub url: String,
}

#[derive(Deserialize, Debug, Default)]
pub struct Watermark {
    /// "livliv" | "text" | "none" | absent
    #[serde(default)]
    pub kind: String,
    /// `false` = corner mark only; default true
    #[serde(default = "yes")]
    pub center: bool,
    #[serde(default)]
    pub text: String,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize, Debug, Default)]
pub struct Meta {
    #[serde(default)]
    pub watermark: Watermark,
    #[serde(default)]
    pub license: License,
}

#[derive(Deserialize, Debug, Default, Clone, Copy)]
pub struct HeadAnchor {
    pub cx: f32,
    pub cy: f32,
    pub rx: f32,
    pub ry: f32,
}

#[derive(Deserialize, Debug, Default)]
pub struct Anchors {
    #[serde(default)]
    pub head: Option<HeadAnchor>,
    #[serde(default)]
    pub neck_y: Option<f32>,
}

/// `[k1, c1, gain, k2, c2]` — two-stage damped spring for a hair chain.
#[derive(Deserialize, Debug, Clone, Copy)]
pub struct SpringChain(pub [f32; 5]);

#[derive(Deserialize, Debug, Default, Clone)]
pub struct HairRig {
    #[serde(default)]
    pub front: Option<SpringChain>,
    #[serde(default)]
    pub back: Option<SpringChain>,
    #[serde(default)]
    pub side: Option<SpringChain>,
}

#[derive(Deserialize, Debug, Default, Clone)]
pub struct BodyRig {
    #[serde(default)]
    pub yaw: f32,
    #[serde(default)]
    pub roll: f32,
    #[serde(default = "one")]
    pub breath: f32,
}

#[derive(Deserialize, Debug, Default, Clone)]
pub struct NeckRig {
    #[serde(default)]
    pub twist: f32,
    #[serde(default)]
    pub reach: f32,
}

#[derive(Deserialize, Debug, Default, Clone)]
pub struct Rig {
    #[serde(default = "one")]
    pub yaw: f32,
    #[serde(default = "one")]
    pub pitch: f32,
    #[serde(default = "one")]
    pub roll: f32,
    #[serde(default)]
    pub bulge: f32,
    /// Whole-head drift toward turn/nod, in head radii.
    #[serde(default = "drift_def")]
    pub drift: f32,
    #[serde(default)]
    pub hair: HairRig,
    #[serde(default = "quarter")]
    pub hair_limit: f32,
    #[serde(default = "one")]
    pub wind: f32,
    #[serde(default = "one")]
    pub breath: f32,
    #[serde(default = "one")]
    pub sway: f32,
    #[serde(default)]
    pub brow: f32,
    #[serde(default)]
    pub body: BodyRig,
    #[serde(default)]
    pub neck: NeckRig,
    #[serde(default)]
    pub jaw: f32,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct Layer {
    pub id: String,
    /// Empty texture path = layer is skipped (tolerant reading of a required field).
    #[serde(default)]
    pub texture: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub group: String,
    #[serde(default)]
    pub role: Option<String>,
    /// Parallax on head turn; front hair positive, back hair negative.
    #[serde(default)]
    pub depth: f32,
    #[serde(default)]
    pub pivot: Option<[f32; 2]>,
    /// Mask texture (lossless); the layer is clipped to it.
    #[serde(default)]
    pub mask: Option<String>,
    /// Texture swapped in while the expression talks (mouth moving).
    #[serde(default)]
    pub talk: Option<String>,
    #[serde(default)]
    pub brow_tex: Option<String>,
    #[serde(default)]
    pub expression: Option<String>,
    /// Layer id that clips this one (iris -> eye whites).
    #[serde(default)]
    pub clip: Option<String>,
    /// Iris travel in pixels `[hx, vy]`.
    #[serde(default)]
    pub range: Option<[f32; 2]>,
    /// `"redrawn"` = this expression drew its own brows.
    #[serde(default)]
    pub brows: Option<String>,
    #[serde(default)]
    pub frames: Option<Vec<String>>,
    #[serde(default)]
    pub visemes: Option<Vec<String>>,
    #[serde(default)]
    pub show: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub hide: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub blush: Option<HashMap<String, f32>>,
}

#[derive(Deserialize, Debug)]
pub struct Model {
    pub format: String,
    pub version: u32,
    pub name: String,
    #[serde(default)]
    pub meta: Meta,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default)]
    pub canvas: [u32; 2],
    #[serde(default)]
    pub rig: Rig,
    #[serde(default)]
    pub anchors: Anchors,
    pub layers: Vec<Layer>,
}

/// One decoded image, ready for upload. RGBA8, **premultiplied**. For masks
/// (`is_mask`) the alpha channel holds the mask value instead.
#[derive(Debug)]
pub struct Decoded {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    pub is_mask: bool,
}

/// All texture paths a layer can reference.
fn referencedTextures(l: &Layer) -> Vec<&str> {
    let mut v = vec![];
    if !l.texture.is_empty() {
        v.push(l.texture.as_str());
    }
    for opt in [&l.mask, &l.talk, &l.brow_tex] {
        if let Some(p) = opt {
            v.push(p.as_str());
        }
    }
    if let Some(fr) = &l.frames {
        for p in fr {
            v.push(p.as_str());
        }
    }
    v
}

#[derive(Debug)]
pub struct Package {
    pub model: Model,
    pub textures: HashMap<String, Decoded>,
}

pub fn load(path: &Path) -> Result<Package, String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("zip open: {e}"))?;
    if zip.len() > MAX_ENTRIES {
        return Err(format!("zip has {} entries (max {MAX_ENTRIES})", zip.len()));
    }

    let mut model_json: Option<String> = None;
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut total: u64 = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| format!("zip entry {i}: {e}"))?;
        // enclosed_name rejects `..`, absolute paths and drive letters.
        let Some(name) = entry.enclosed_name() else {
            return Err(format!(
                "unsafe entry name: {:?}",
                entry.name().unwrap_or_default()
            ));
        };
        let name = name.to_string_lossy().replace('\\', "/");
        // OS junk from "compress folder" archives.
        if name.starts_with("__MACOSX/")
            || name.rsplit('/').next().unwrap_or("").starts_with("._")
            || name.ends_with(".DS_Store")
            || name.ends_with("Thumbs.db")
        {
            continue;
        }
        total += entry.size();
        if total > MAX_TOTAL_BYTES {
            return Err("package exceeds 256 MB uncompressed".into());
        }
        let mut buf = Vec::with_capacity(entry.size().min(64 * 1024 * 1024) as usize);
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("read {name}: {e}"))?;
        if name == "model.json" {
            model_json = Some(String::from_utf8_lossy(&buf).into_owned());
        } else {
            files.push((name, buf));
        }
    }

    let json = model_json.ok_or("model.json missing from package")?;
    let model: Model = serde_json::from_str(&json).map_err(|e| format!("model.json: {e}"))?;

    if model.format != "livliv-model" {
        return Err(format!("format is {:?}, not livliv-model", model.format));
    }
    if model.version != 4 {
        return Err(format!(
            "model major version {} unsupported (player reads v4)",
            model.version
        ));
    }
    for r in &model.requires {
        if r == "full_body" || r == "toggles" {
            return Err(format!("requires '{r}' — not supported by this player"));
        }
    }
    for l in &model.layers {
        if !GROUPS.contains(&l.group.as_str()) {
            return Err(format!("layer '{}' has unknown group {:?}", l.id, l.group));
        }
    }
    let [cw, ch] = model.canvas;
    if cw < 16 || ch < 16 || cw > 8192 || ch > 8192 {
        return Err(format!("canvas {cw}x{ch} out of range"));
    }

    // Decode only the textures layers actually reference.
    let wanted: HashMap<&str, ()> = model
        .layers
        .iter()
        .flat_map(|l| referencedTextures(l))
        .map(|p| (p, ()))
        .collect();
    let mut textures: HashMap<String, Decoded> = HashMap::new();
    for (name, bytes) in &files {
        if !wanted.contains_key(&name.as_str()) {
            continue;
        }
        textures.insert(name.clone(), decode(bytes, name)?);
    }
    // Every referenced texture must be present — otherwise the model is broken.
    for l in &model.layers {
        for p in referencedTextures(l) {
            if !textures.contains_key(p) {
                return Err(format!("layer '{}' references missing texture {p}", l.id));
            }
        }
    }

    Ok(Package { model, textures })
}

/// Decode an image to premultiplied RGBA8. Masks keep their raw shape: if the
/// image carries transparency the mask value is its alpha, otherwise its
/// luma (lossless grey masks on opaque backgrounds).
fn decode(bytes: &[u8], name: &str) -> Result<Decoded, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("decode {name}: {e}"))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let mut rgba = img.into_raw();

    let is_mask = name.contains("mask");
    let mut has_alpha = false;
    for px in rgba.chunks_exact(4) {
        if px[3] != 255 {
            has_alpha = true;
            break;
        }
    }
    if is_mask && !has_alpha {
        // Opaque grey mask: use luma as the mask value.
        for px in rgba.chunks_exact_mut(4) {
            let l = (px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114) / 1000;
            let a = l.min(255) as u8;
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            px[3] = a;
        }
    } else {
        // Premultiply straight alpha (spec: textures are not premultiplied).
        for px in rgba.chunks_exact_mut(4) {
            let a = px[3] as u32;
            px[0] = (px[0] as u32 * a / 255) as u8;
            px[1] = (px[1] as u32 * a / 255) as u8;
            px[2] = (px[2] as u32 * a / 255) as u8;
        }
    }
    Ok(Decoded {
        w,
        h,
        rgba,
        is_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_ai_claude_package() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/ai-claude.livliv");
        if !path.exists() {
            eprintln!("skip: assets/ai-claude.livliv not present");
            return;
        }
        let pkg = load(&path).expect("ai-claude must parse");
        assert_eq!(pkg.model.version, 4);
        assert_eq!(pkg.model.name, "ai-claude-nb3-native-rgba");
        assert_eq!(pkg.model.canvas, [1152, 1536]);
        assert!(!pkg.model.layers.is_empty());
        assert_eq!(pkg.model.requires, Vec::<String>::new());
        // Converter packs ship without a watermark.
        assert_eq!(pkg.model.meta.watermark.kind, "none");
        assert!(!pkg.model.meta.watermark.center);
        // Eye roles present; the converter clips irises to the sclera layer.
        let eye = pkg
            .model
            .layers
            .iter()
            .find(|l| l.role.as_deref() == Some("eye_L"))
            .expect("eye_L layer");
        assert_eq!(eye.id, "eye_L_sclera");
        let iris = pkg
            .model
            .layers
            .iter()
            .find(|l| l.role.as_deref() == Some("iris_L"))
            .expect("iris_L layer");
        assert_eq!(iris.clip.as_deref(), Some("eye_L_sclera"));
        assert!(iris.range.is_some());
        // Mouth carries viseme frames.
        let mouth = pkg
            .model
            .layers
            .iter()
            .find(|l| l.role.as_deref() == Some("mouth"))
            .expect("mouth layer");
        assert!(mouth.frames.as_ref().map_or(false, |f| f.len() >= 3));
        assert!(mouth.visemes.as_ref().map_or(false, |v| v.len() >= 3));
    }

    #[test]
    fn rejects_unknown_group() {
        // A one-layer package with a bogus group must be refused.
        let dir = std::env::temp_dir().join("ciel_livliv_test_reject");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut w = zip::ZipWriter::new(std::fs::File::create(dir.join("bad.livliv")).unwrap());
        let opts: zip::write::SimpleFileOptions = zip::write::SimpleFileOptions::default();
        w.start_file("model.json", opts).unwrap();
        w.write_all(
            br#"{"format":"livliv-model","version":4,"name":"x","canvas":[64,64],
                 "layers":[{"id":"a","texture":"t.png","x":0,"y":0,"w":8,"h":8,"group":"tail"}]}"#
                as &[u8],
        )
        .unwrap();
        w.start_file("t.png", opts).unwrap();
        w.write_all(&png_1x1()).unwrap();
        w.finish().unwrap();
        let err = load(&dir.join("bad.livliv")).unwrap_err();
        assert!(err.contains("unknown group"), "got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn png_1x1() -> Vec<u8> {
        let img = image::RgbaImage::new(1, 1);
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }
}