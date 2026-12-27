// Offscreen wgpu renderer. Draws premultiplied-alpha RGBA quads into an
// RGBA8 target, then reads the frame back to the CPU for the SDL blit.
// All rig maths happens on the Rust side (mod.rs), so this stays a dumb
// rasteriser: canvas-space quads -> NDC -> sample texture * tint -> blend.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

/// The puppet renders at 2× the canvas (capped by MAX_SIDE) so the SDL
/// linear upscale at zoom ≤ 2.5 still shows source detail instead of
/// blocky pixels.
const SUPERSAMPLE: f32 = 2.0;
/// Hard cap on the render scale ratio (2× of the 1152×1536 canvas).
const MAX_SIDE: u32 = 3072;
/// Copy buffers require bytes-per-row to be a multiple of 256.
const ROW_ALIGN_PX: u32 = 64; // 64 * 4 bytes

const SHADER: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: f32,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: f32,
};

@vertex
fn vs_main(v: VIn) -> VOut {
    var o: VOut;
    o.clip = vec4<f32>(v.pos, 0.0, 1.0);
    o.uv = v.uv;
    o.tint = v.tint;
    return o;
}

@fragment
fn fs_main(v: VOut) -> @location(0) vec4<f32> {
    let c = textureSample(tex, samp, v.uv);
    return vec4<f32>(c.rgb * v.tint, c.a * v.tint);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 2],
    uv: [f32; 2],
    tint: f32,
}

/// One quad in canvas coordinates. Corners arrive already rig-transformed
/// (head rotation, parallax, springs); `uv` is the texture rect
/// `[u0, v0, u1, v1]` in normalised texture space.
pub struct Quad {
    pub texture: usize,
    pub tl: [f32; 2],
    pub tr: [f32; 2],
    pub br: [f32; 2],
    pub bl: [f32; 2],
    pub uv: [f32; 4],
    pub tint: f32,
}

struct TexSlot {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    w: u32,
    h: u32,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    canvas_w: f32,
    canvas_h: f32,
    /// Padded target width in pixels (multiple of ROW_ALIGN_PX).
    tex_w: u32,
    tex_h: u32,
    /// Unpadded content size — the only part of the frame that is real image.
    logical_w: u32,
    logical_h: u32,
    slots: Vec<Option<TexSlot>>,
    /// Reused across frames; only recreated when a model needs more quads.
    vert_buf: wgpu::Buffer,
    vert_cap: u64,
    read_bufs: [wgpu::Buffer; 2],
    read_idx: usize,
    /// Frame bytes with row padding, valid until the next `render`.
    frame: Vec<u8>,
    frame_stride: u32,
}

#[derive(Debug)]
pub struct InitError(pub String);
impl std::fmt::Display for InitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for InitError {}

impl Renderer {
    pub fn new(canvas_w: u32, canvas_h: u32) -> Result<Renderer, InitError> {
        let err = |e: String| InitError(e);

        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::GL;
        let instance = wgpu::Instance::new(desc);

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| err(format!("no GPU adapter: {e}")))?;

        let (device, queue) = pollster::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor::default()),
        )
        .map_err(|e| err(format!("device request failed: {e}")))?;

        // Target size: supersample the canvas, cap the ratio, pad the width
        // to the copy-row alignment (no pow2 bump — wgpu needs no pow2 for
        // level-0 ClampToEdge sampling and the padding wasted ~45% memory).
        let scale = (MAX_SIDE as f32 / (canvas_w.max(canvas_h) as f32)).min(SUPERSAMPLE);
        let logical_w = (canvas_w as f32 * scale).ceil().max(1.0) as u32;
        let tex_h = (canvas_h as f32 * scale).ceil().max(1.0) as u32;
        let mut tex_w = (canvas_w as f32 * scale).ceil().max(1.0) as u32;
        tex_w = tex_w.max(ROW_ALIGN_PX);
        let tex_w = tex_w.div_ceil(ROW_ALIGN_PX) * ROW_ALIGN_PX;

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("livliv-target"),
            size: wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("livliv-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER)),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("livliv-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("livliv-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("livliv-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("livliv-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            format: wgpu::VertexFormat::Float32x2,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            offset: 8,
                            format: wgpu::VertexFormat::Float32x2,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            offset: 16,
                            format: wgpu::VertexFormat::Float32,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        // Textures are premultiplied on the CPU.
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let read_size = (tex_w * tex_h * 4) as u64;
        let read_bufs = [0, 1].map(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if i == 0 { "livliv-read-a" } else { "livliv-read-b" }),
                size: read_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        // Room for 256 quads; render() recreates it only if a model exceeds
        // this. Reusing one buffer avoids leaking a fresh GPU allocation
        // per frame ("Not enough memory left" after a long session).
        let vert_cap = 256 * 6 * std::mem::size_of::<Vertex>() as u64;
        let vert_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("livliv-quads"),
            size: vert_cap,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Renderer {
            vert_buf,
            vert_cap,
            device,
            queue,
            pipeline,
            sampler,
            target,
            target_view,
            canvas_w: canvas_w as f32,
            canvas_h: canvas_h as f32,
            tex_w,
            tex_h,
            logical_w,
            logical_h: tex_h,
            slots: Vec::new(),
            read_bufs,
            read_idx: 0,
            frame: vec![0; read_size as usize],
            frame_stride: tex_w * 4,
        })
    }

    /// Dimensions of an uploaded texture slot (for UV computation).
    pub fn slot_size(&self, slot: usize) -> Option<(u32, u32)> {
        self.slots.get(slot)?.as_ref().map(|s| (s.w, s.h))
    }

    /// Upload (or re-upload in place) an RGBA8 premultiplied image.
    pub fn upload(&mut self, slot: usize, w: u32, h: u32, rgba: &[u8]) {
        while self.slots.len() <= slot {
            self.slots.push(None);
        }
        let recreate = match &self.slots[slot] {
            None => true,
            Some(s) => s.w != w || s.h != h,
        };
        if recreate {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("livliv-tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("livliv-bg"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.slots[slot] = Some(TexSlot {
                texture,
                view,
                bind_group,
                w,
                h,
            });
        }
        let s = self.slots[slot].as_ref().unwrap();
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &s.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Draw the frame and read it back. Returns the RGBA8 frame bytes,
    /// row-padded to `frame_stride()`; valid until the next call.
    pub fn render(&mut self, quads: &[Quad]) -> &[u8] {
        // Draw in layer order: quads arrive back-to-front and blending
        // depends on that order, so never reorder them (no per-texture
        // batching — HashMap order would scramble the layers).
        let live: Vec<&Quad> = quads.iter().filter(|q| q.tint > 0.004).collect();

        let mut enc =
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            if !live.is_empty() {
                // The target is wider than the logical content (row
                // alignment + pow2 padding); squeeze NDC so the canvas
                // occupies exactly the logical_w x logical_h region the
                // CPU blit reads back.
                let sx = self.logical_w as f32 / self.tex_w as f32;
                let sy = self.logical_h as f32 / self.tex_h as f32;
                let verts: Vec<Vertex> = live
                    .iter()
                    .flat_map(|q| quad_vertices(q, self.canvas_w, self.canvas_h, sx, sy))
                    .collect();
                let bytes = bytemuck::cast_slice(&verts);
                let need = bytes.len() as u64;
                if need > self.vert_cap {
                    self.vert_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("livliv-quads"),
                        size: need,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.vert_cap = need;
                }
                self.queue.write_buffer(&self.vert_buf, 0, bytes);
                let stride = std::mem::size_of::<Vertex>() as u64;
                for (i, q) in live.iter().enumerate() {
                    let Some(Some(tex)) = self.slots.get(q.texture) else {
                        continue;
                    };
                    let lo = (i * 6) as u64 * stride;
                    pass.set_bind_group(0, &tex.bind_group, &[]);
                    pass.set_vertex_buffer(0, self.vert_buf.slice(lo..lo + 6 * stride));
                    pass.draw(0..6, 0..1);
                }
            }
        }

        // Copy the target into the readback buffer (ping-pong so the previous
        // frame's mapping never blocks a new write).
        let read = &self.read_bufs[self.read_idx];
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.tex_w * 4),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: self.tex_w,
                height: self.tex_h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([enc.finish()]);

        // Wait for the copy, then snapshot into `frame`.
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                eprintln!("livliv readback failed: {e}");
                return &self.frame;
            }
            Err(_) => return &self.frame,
        }
        {
            let Ok(mapped) = read.get_mapped_range(..) else {
                read.unmap();
                return &self.frame;
            };
            self.frame.copy_from_slice(&mapped);
        }
        read.unmap();
        self.read_idx ^= 1;
        &self.frame
    }

    /// Row stride of the frame returned by `render` (padded to 256 B).
    pub fn frame_stride(&self) -> u32 {
        self.frame_stride
    }

    /// Padded target size in pixels (what `render` returns).
    pub fn frame_size(&self) -> (u32, u32) {
        (self.tex_w, self.tex_h)
    }

    /// Unpadded content size — blit only this much of each row.
    pub fn logical_size(&self) -> (u32, u32) {
        (self.logical_w, self.logical_h)
    }
}

/// Tessellate a quad into 6 vertices (two triangles), mapping canvas
/// coordinates to NDC and the texture rect to UVs.
fn quad_vertices(q: &Quad, cw: f32, ch: f32, sx: f32, sy: f32) -> [Vertex; 6] {
    let to_ndc = |p: [f32; 2]| -> [f32; 2] {
        [(2.0 * p[0] / cw) * sx - 1.0, 1.0 - (2.0 * p[1] / ch) * sy]
    };
    let [u0, v0, u1, v1] = q.uv;
    let v = |p: [f32; 2], uv: [f32; 2]| Vertex {
        pos: to_ndc(p),
        uv,
        tint: q.tint,
    };
    let tl = v(q.tl, [u0, v0]);
    let tr = v(q.tr, [u1, v0]);
    let br = v(q.br, [u1, v1]);
    let bl = v(q.bl, [u0, v1]);
    [tl, tr, bl, tr, br, bl]
}