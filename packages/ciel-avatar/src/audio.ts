// Lip-sync audio sources: relayed TTS wav (silent analysis; the audible copy
// plays through the local speaker) and live mic.
// Each exposes a smoothed mouth envelope in 0..1; null means "no source active"
// so the expression value stays in control of the mouth.

function rms(an: AnalyserNode, buf: Uint8Array<ArrayBuffer>): number {
  an.getByteTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = (buf[i] - 128) / 128;
    sum += v * v;
  }
  return Math.sqrt(sum / buf.length);
}

export class LipSync {
  private ctx: AudioContext | null = null;
  private micStream: MediaStream | null = null;
  private micAnalyser: AnalyserNode | null = null;
  private ttsAnalyser: AnalyserNode | null = null;
  private ttsGain: GainNode | null = null;
  private ttsPlaying = false;
  private micLevel = 0;
  private ttsLevel = 0;
  private buf: Uint8Array<ArrayBuffer> = new Uint8Array(2048);

  get speaking(): boolean {
    return this.ttsPlaying;
  }

  private ensureCtx(): AudioContext {
    if (!this.ctx) this.ctx = new AudioContext();
    if (this.ctx.state === "suspended") void this.ctx.resume();
    return this.ctx;
  }

  async enableMic(): Promise<void> {
    const ctx = this.ensureCtx();
    this.micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const src = ctx.createMediaStreamSource(this.micStream);
    const an = ctx.createAnalyser();
    an.fftSize = 2048;
    src.connect(an); // analysis only: never route mic to speakers (feedback)
    this.micAnalyser = an;
  }

  disableMic(): void {
    this.micStream?.getTracks().forEach((t) => t.stop());
    this.micStream = null;
    this.micAnalyser = null;
    this.micLevel = 0;
  }

  /**
   * Play a base64 wav (16-bit PCM) and let its envelope drive the mouth.
   * `audible` decides who owns the sound: in standalone mode the voice
   * daemon plays on its local speakers, so the page copy stays silent and
   * only drives lip-sync; in backend mode (--no-speaker) the page is the
   * speaker and must play it.
   */
  async playWav(b64: string, audible: boolean): Promise<void> {
    const ctx = this.ensureCtx();
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const audio = await ctx.decodeAudioData(bytes.buffer);
    if (!this.ttsAnalyser) {
      this.ttsAnalyser = ctx.createAnalyser();
      this.ttsAnalyser.fftSize = 2048;
      // The analyser always sees the signal (lip-sync); the gain node
      // decides audibility per message (see playWav docs).
      this.ttsGain = ctx.createGain();
      this.ttsGain.gain.value = 0;
      this.ttsAnalyser.connect(this.ttsGain);
      this.ttsGain.connect(ctx.destination);
    }
    if (this.ttsGain) this.ttsGain.gain.value = audible ? 1 : 0;
    const src = ctx.createBufferSource();
    src.buffer = audio;
    src.connect(this.ttsAnalyser);
    src.onended = () => {
      this.ttsPlaying = false;
      this.ttsLevel = 0;
    };
    this.ttsPlaying = true;
    src.start();
  }

  /** Current mouth level, or null when no audio source is active. */
  mouth(): number | null {
    if (this.ttsPlaying && this.ttsAnalyser) {
      const target = Math.min(1, rms(this.ttsAnalyser, this.buf) * 5);
      this.ttsLevel += (target - this.ttsLevel) * (target > this.ttsLevel ? 0.55 : 0.18);
      return this.ttsLevel;
    }
    if (this.micAnalyser) {
      const target = Math.min(1, rms(this.micAnalyser, this.buf) * 5);
      this.micLevel += (target - this.micLevel) * (target > this.micLevel ? 0.55 : 0.18);
      return this.micLevel;
    }
    return null;
  }
}
