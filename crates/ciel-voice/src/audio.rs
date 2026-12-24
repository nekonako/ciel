//! Audio I/O: microphone capture (resampled to 16 kHz mono) and speaker
//! playback fed from a shared queue.

use std::collections::VecDeque;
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
}

impl PlaybackQueue {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(VecDeque::new()),
        })
    }

    pub fn push(&self, samples: &[f32]) {
        if let Ok(mut q) = self.inner.lock() {
            q.extend(samples.iter().copied());
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|q| q.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn take_f32(&self, out: &mut [f32]) {
        match self.inner.lock() {
            Ok(mut q) => {
                for slot in out.iter_mut() {
                    *slot = q.pop_front().unwrap_or(0.0);
                }
            }
            Err(_) => out.fill(0.0),
        }
    }

    fn take_i16(&self, out: &mut [i16]) {
        match self.inner.lock() {
            Ok(mut q) => {
                for slot in out.iter_mut() {
                    let s = q.pop_front().unwrap_or(0.0);
                    *slot = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                }
            }
            Err(_) => out.fill(0),
        }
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
    let CaptureState { resampler, pending, gain } = &mut *st;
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

/// Speaker playback: opens an output device at the TTS sample rate and plays
/// whatever [`PlaybackQueue`] contains (silence when empty).
pub struct Speaker {
    #[allow(dead_code)]
    stream: cpal::Stream,
}

impl Speaker {
    pub fn start(
        device_hint: Option<&str>,
        sample_rate: u32,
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
        // Keep the device's channel count / buffer size, force the TTS rate.
        // The sample format is chosen by the callback type below.
        let base = default_cfg.config();
        let cfg = cpal::StreamConfig {
            channels: base.channels,
            sample_rate: cpal::SampleRate(sample_rate),
            buffer_size: base.buffer_size,
        };

        let err_fn = |err| tracing::error!(%err, "speaker stream error");
        let stream = match default_cfg.sample_format() {
            cpal::SampleFormat::F32 => {
                let q = Arc::clone(&queue);
                device.build_output_stream(
                    &cfg,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        q.take_f32(data);
                    },
                    err_fn,
                    None,
                )?
            }
            cpal::SampleFormat::I16 => {
                let q = Arc::clone(&queue);
                device.build_output_stream(
                    &cfg,
                    move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                        q.take_i16(data);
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
            rate = cfg.sample_rate.0,
            "speaker playback started"
        );
        Ok(Self { stream })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
