//! Audio I/O: microphone capture (resampled to 16 kHz mono) and speaker
//! playback fed from a shared queue.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Streaming linear-interpolation resampler (FIFO-backed).
pub struct Resampler {
    buf: VecDeque<f32>,
    pos: f64,
    step: f64, // input samples per output sample
}

impl Resampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Self {
        Self {
            buf: VecDeque::new(),
            pos: 0.0,
            step: from_rate as f64 / to_rate as f64,
        }
    }

    /// Push input samples; append resampled output to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.buf.extend(input.iter().copied());
        while (self.pos + 1.0) < self.buf.len() as f64 {
            let i = self.pos.floor() as usize;
            let frac = (self.pos - i as f64) as f32;
            let s0 = self.buf[i];
            let s1 = self.buf[i + 1];
            out.push(s0 + (s1 - s0) * frac);
            self.pos += self.step;
            if i >= 1024 {
                for _ in 0..i {
                    self.buf.pop_front();
                }
                self.pos -= i as f64;
            }
        }
    }
}

/// Shared playback queue: TTS threads push, the cpal callback pops.
pub struct PlaybackQueue {
    inner: Mutex<VecDeque<f32>>,
    /// Total samples handed to the queue (diagnostics).
    pushed: std::sync::atomic::AtomicU64,
    /// Total samples the speaker callback has consumed (diagnostics).
    consumed: std::sync::atomic::AtomicU64,
    /// Largest absolute amplitude seen in the queue, f32 bits (diagnostics).
    peak_bits: std::sync::atomic::AtomicU32,
    /// Number of times the speaker callback has called `drain_f32`
    /// (diagnostics: ticks grow => callback alive; 0 => stream never fires).
    ticks: std::sync::atomic::AtomicU64,
}

impl PlaybackQueue {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(VecDeque::new()),
            pushed: std::sync::atomic::AtomicU64::new(0),
            consumed: std::sync::atomic::AtomicU64::new(0),
            peak_bits: std::sync::atomic::AtomicU32::new(0),
            ticks: std::sync::atomic::AtomicU64::new(0),
        })
    }

    pub fn pushed(&self) -> u64 {
        self.pushed.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn consumed(&self) -> u64 {
        self.consumed.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// How many times the speaker callback drained the queue.
    pub fn ticks(&self) -> u64 {
        self.ticks.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Largest amplitude the queue has ever carried, as f32.
    pub fn peak(&self) -> f32 {
        f32::from_bits(self.peak_bits.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn note_peak(&self, samples: &[f32]) {
        let peak = samples.iter().fold(0f32, |m, s| m.max(s.abs()));
        if peak > 0.0 {
            self.peak_bits.fetch_max(peak.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn push(&self, samples: &[f32]) {
        if let Ok(mut q) = self.inner.lock() {
            q.extend(samples.iter().copied());
        }
        self.note_peak(samples);
        self.pushed
            .fetch_add(samples.len() as u64, Ordering::Relaxed);
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|q| q.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pop up to `cap` queued samples into `out` (clear it first). Used by the
    /// speaker callback (with resampling) and by backend mode's virtual drain.
    pub fn drain_f32(&self, out: &mut Vec<f32>, cap: usize) {
        self.ticks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Ok(mut q) = self.inner.lock() {
            for _ in 0..cap {
                match q.pop_front() {
                    Some(s) => out.push(s),
                    None => break,
                }
            }
        }
        self.consumed.fetch_add(out.len() as u64, Ordering::Relaxed);
    }
}

fn downmix_f32(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn downmix_i16(data: &[i16], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
    }
    data.chunks(channels)
        .map(|frame| {
            frame
                .iter()
                .map(|&s| s as f32 / i16::MAX as f32)
                .sum::<f32>()
                / channels as f32
        })
        .collect()
}

fn downmix_u16(data: &[u16], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data
            .iter()
            .map(|&s| (s as f32 - 32768.0) / 32768.0)
            .collect();
    }
    data.chunks(channels)
        .map(|frame| {
            frame
                .iter()
                .map(|&s| (s as f32 - 32768.0) / 32768.0)
                .sum::<f32>()
                / channels as f32
        })
        .collect()
}

struct CaptureState {
    resampler: Resampler,
    pending: Vec<f32>,
    /// Digital pre-amplification applied to raw mic samples before
    /// resampling (see `Mic::start`'s `mic_gain`). Clamped to [-1, 1].
    gain: f32,
}

/// Microphone capture: opens an input stream, downmixes to mono, resamples
/// to `target_rate` and sends ~100 ms chunks through `tx` (drops on backpressure).
pub struct Mic {
    #[allow(dead_code)]
    stream: cpal::Stream,
}

impl Mic {
    /// `mic_gain` multiplies captured samples before resampling — useful
    /// when the system input level is too low for whisper (< ~0.05 rms on
    /// speech) and it hallucinates noise tags. 1.0 = unchanged.
    pub fn start(
        device_hint: Option<&str>,
        target_rate: u32,
        tx: std::sync::mpsc::Sender<Vec<f32>>,
        mic_gain: f32,
    ) -> anyhow::Result<Self> {
        let host = cpal::default_host();
        let device = match device_hint {
            Some(hint) => {
                let hint = hint.to_lowercase();
                host.input_devices()?
                    .find(|d| {
                        d.name()
                            .map(|n| n.to_lowercase().contains(&hint))
                            .unwrap_or(false)
                    })
                    .ok_or_else(|| anyhow::anyhow!("no input device matching '{hint}'"))?
            }
            None => host
                .default_input_device()
                .ok_or_else(|| anyhow::anyhow!("no default input device"))?,
        };

        let supported = device.default_input_config()?;
        let channels = supported.config().channels as usize;
        let device_rate = supported.sample_rate().0;
        let sample_format = supported.sample_format();

        let state = Arc::new(Mutex::new(CaptureState {
            resampler: Resampler::new(device_rate, target_rate),
            pending: Vec::new(),
            gain: mic_gain,
        }));
        let err_fn = |err| tracing::error!(%err, "mic stream error");

        let stream = match sample_format {
            cpal::SampleFormat::F32 => {
                let st = Arc::clone(&state);
                device.build_input_stream(
                    &supported.config(),
                    move |data: &[f32], _: &cpal::InputCallbackInfo| {
                        let mono = downmix_f32(data, channels);
                        feed(&st, &mono, &tx);
                    },
                    err_fn,
                    None,
                )?
            }
            cpal::SampleFormat::I16 => {
                let st = Arc::clone(&state);
                device.build_input_stream(
                    &supported.config(),
                    move |data: &[i16], _: &cpal::InputCallbackInfo| {
                        let mono = downmix_i16(data, channels);
                        feed(&st, &mono, &tx);
                    },
                    err_fn,
                    None,
                )?
            }
            cpal::SampleFormat::U16 => {
                let st = Arc::clone(&state);
                device.build_input_stream(
                    &supported.config(),
                    move |data: &[u16], _: &cpal::InputCallbackInfo| {
                        let mono = downmix_u16(data, channels);
                        feed(&st, &mono, &tx);
                    },
                    err_fn,
                    None,
                )?
            }
            other => anyhow::bail!("unsupported mic sample format: {other:?}"),
        };
        stream.play()?;
        tracing::info!(
            device = %device.name().unwrap_or_default(),
            rate = device_rate,
            channels,
            "microphone capture started"
        );
        Ok(Self { stream })
    }
}

/// Resample + batch mono samples into ~100 ms chunks for the pipeline.
fn feed(state: &Arc<Mutex<CaptureState>>, mono: &[f32], tx: &std::sync::mpsc::Sender<Vec<f32>>) {
    let Ok(mut st) = state.lock() else {
        return;
    };
    let CaptureState {
        resampler,
        pending,
        gain,
    } = &mut *st;
    let samples: Vec<f32> = if (*gain - 1.0).abs() > f32::EPSILON {
        mono.iter().map(|&s| (s * *gain).clamp(-1.0, 1.0)).collect()
    } else {
        mono.to_vec()
    };
    resampler.push(&samples, pending);
    while st.pending.len() >= 1600 {
        let chunk: Vec<f32> = st.pending.drain(..1600).collect();
        // The channel is unbounded so send() never blocks the audio thread;
        // it only fails once the pipeline is gone.
        if tx.send(chunk).is_err() {
            tracing::debug!("mic channel closed, dropping chunk");
        }
    }
}

/// Speaker playback: opens the output device at its *native* clock and plays
/// whatever [`PlaybackQueue`] contains (silence when empty). TTS samples
/// (22.05 kHz) are linearly resampled to the device rate on the fly.
///
/// Forcing the stream to the TTS rate instead is what made local playback
/// sound chipmunk-fast and crackly: macOS CoreAudio keeps the hardware clock
/// (44.1/48 kHz on built-in devices) no matter what rate a stream config asks
/// for, so 22.05 kHz samples get consumed ~2.2x too fast. The avatar page
/// played the same audio correctly because a WAV header carries its rate.
pub struct Speaker {
    #[allow(dead_code)]
    stream: cpal::Stream,
}

/// Streaming resampler state shared across speaker callbacks.
struct PlayState {
    resampler: Resampler,
    /// Resampled samples the callback has not consumed yet.
    pending: VecDeque<f32>,
}

/// Pull queued TTS samples, resample them to the device rate, and fill `out`
/// (zero-padded when the queue runs dry).
///
/// `channels` is the output stream's channel count: the TTS/queue side is
/// always mono, so on a stereo (or wider) device each sample must be written
/// to every channel slot of its frame. Writing consecutive mono samples into
/// interleaved slots instead makes the device read two samples as one frame:
/// audio plays `channels`x too fast with pitch shifted up (the "squeaky,
/// rushed voice" bug on stereo Macs, while the browser avatar — which gets
/// an explicit rate in the WAV header — stayed clear).
fn fill_output(
    state: &Arc<Mutex<PlayState>>,
    queue: &PlaybackQueue,
    channels: usize,
    out: &mut [f32],
) {
    let Ok(mut st) = state.lock() else {
        out.fill(0.0);
        return;
    };
    let mut src = Vec::with_capacity(out.len() + 16);
    // Up to 4x the callback length in source samples: enough headroom for the
    // resampler without letting a backlog build up behind the speaker.
    queue.drain_f32(&mut src, out.len() * 4 + 64);
    let mut resampled = Vec::new();
    st.resampler.push(&src, &mut resampled);
    st.pending.extend(resampled);
    if channels <= 1 {
        for slot in out.iter_mut() {
            *slot = st.pending.pop_front().unwrap_or(0.0);
        }
    } else {
        // Interleaved multi-channel: repeat each mono sample across its frame.
        let mut i = 0;
        while i < out.len() {
            let s = st.pending.pop_front().unwrap_or(0.0);
            for slot in out[i..].iter_mut().take(channels) {
                *slot = s;
            }
            i += channels;
        }
    }
}

impl Speaker {
    pub fn start(
        device_hint: Option<&str>,
        tts_rate: u32,
        queue: Arc<PlaybackQueue>,
    ) -> anyhow::Result<Self> {
        let host = cpal::default_host();
        let device = match device_hint {
            Some(hint) => {
                let hint = hint.to_lowercase();
                host.output_devices()?
                    .find(|d| {
                        d.name()
                            .map(|n| n.to_lowercase().contains(&hint))
                            .unwrap_or(false)
                    })
                    .ok_or_else(|| anyhow::anyhow!("no output device matching '{hint}'"))?
            }
            None => host
                .default_output_device()
                .ok_or_else(|| anyhow::anyhow!("no default output device"))?,
        };

        let default_cfg = device.default_output_config()?;
        let device_rate = default_cfg.sample_rate().0;
        // Keep the device's own clock, channels and buffer size — never force
        // a foreign sample rate (see the type docs above).
        let base = default_cfg.config();
        let cfg = cpal::StreamConfig {
            channels: base.channels,
            sample_rate: cpal::SampleRate(device_rate),
            buffer_size: base.buffer_size,
        };

        let state = Arc::new(Mutex::new(PlayState {
            resampler: Resampler::new(tts_rate, device_rate),
            pending: VecDeque::new(),
        }));
        let err_fn = |err| tracing::error!(%err, "speaker stream error");
        let channels = cfg.channels as usize;
        let stream = match default_cfg.sample_format() {
            cpal::SampleFormat::F32 => {
                let st = Arc::clone(&state);
                let q = Arc::clone(&queue);
                device.build_output_stream(
                    &cfg,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        fill_output(&st, &q, channels, data);
                    },
                    err_fn,
                    None,
                )?
            }
            cpal::SampleFormat::I16 => {
                let st = Arc::clone(&state);
                let q = Arc::clone(&queue);
                // Scratch buffer kept inside the (FnMut) callback: no
                // per-block allocation on the audio thread.
                let mut tmp: Vec<f32> = Vec::new();
                device.build_output_stream(
                    &cfg,
                    move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                        tmp.clear();
                        tmp.resize(data.len(), 0.0);
                        fill_output(&st, &q, channels, &mut tmp);
                        for (slot, s) in data.iter_mut().zip(tmp.iter()) {
                            *slot = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                        }
                    },
                    err_fn,
                    None,
                )?
            }
            other => anyhow::bail!("unsupported speaker format: {other:?}"),
        };
        stream.play()?;
        tracing::info!(
            device = %device.name().unwrap_or_default(),
            tts_rate,
            device_rate,
            "speaker playback started"
        );
        Ok(Self { stream })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mono queue + stereo device: every frame must repeat the mono sample,
    /// so N mono samples span N frames (2N slots) — not N slots read as N/2
    /// frames (the 2x-speed chipmunk bug).
    #[test]
    fn fill_output_stereo_duplicates_mono_frames() {
        let queue = PlaybackQueue::new();
        let state = Arc::new(Mutex::new(PlayState {
            resampler: Resampler::new(16000, 16000),
            pending: VecDeque::new(),
        }));
        queue.push(&[1.0, -1.0, 0.5, -0.5]);
        let mut out = [0.0f32; 8];
        fill_output(&state, &queue, 2, &mut out);
        // The resampler holds the newest sample until its successor arrives,
        // so only 3 frames come out of this call; the rest zero-pads.
        assert_eq!(out, [1.0, 1.0, -1.0, -1.0, 0.5, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn fill_output_mono_is_unchanged() {
        let queue = PlaybackQueue::new();
        let state = Arc::new(Mutex::new(PlayState {
            resampler: Resampler::new(16000, 16000),
            pending: VecDeque::new(),
        }));
        queue.push(&[1.0, -1.0, 0.5, -0.5]);
        let mut out = [0.0f32; 4];
        fill_output(&state, &queue, 1, &mut out);
        assert_eq!(out, [1.0, -1.0, 0.5, 0.0]);
    }

    #[test]
    fn resample_44100_to_16000_length() {
        let mut r = Resampler::new(44100, 16000);
        let mut out = Vec::new();
        // 1 second of input at 44.1k -> ~0.36s... no: 44100 input samples -> 16000 output
        let input: Vec<f32> = (0..44100).map(|i| (i as f32 * 0.001).sin()).collect();
        r.push(&input, &mut out);
        assert!((out.len() as i64 - 16000).abs() <= 2, "got {}", out.len());
    }

    #[test]
    fn resample_identity() {
        let mut r = Resampler::new(16000, 16000);
        let mut out = Vec::new();
        let input: Vec<f32> = (0..1600).map(|i| i as f32 / 1600.0).collect();
        r.push(&input, &mut out);
        assert_eq!(out.len(), input.len() - 1); // last sample waits for a successor
        for (a, b) in out.iter().zip(input.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn resample_continuous_across_pushes() {
        // Pushing in small pieces must not duplicate/drop samples.
        let mut r = Resampler::new(48000, 16000);
        let mut out = Vec::new();
        let input: Vec<f32> = (0..48000).map(|i| (i as f32 * 0.01).sin()).collect();
        for chunk in input.chunks(480) {
            r.push(chunk, &mut out);
        }
        assert!((out.len() as i64 - 16000).abs() <= 3, "got {}", out.len());
    }
}
