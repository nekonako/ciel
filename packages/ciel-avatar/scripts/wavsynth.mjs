// Minimal "voice-like" wav synthesizer: vowel-shaped buzz with per-syllable
// envelopes. Used as TTS fallback when no real TTS model is installed, and by
// the talk demo, so the lip-sync pipeline can be exercised end to end.

const SR = 16000;

export function synthSpeech(text) {
  const samples = [];
  const push = (n, fn) => {
    for (let i = 0; i < n; i++) samples.push(fn(i / SR));
  };

  // Group characters into vowel-centric syllables with pauses on punctuation.
  const syllables = [];
  let cur = null;
  for (const ch of text.toLowerCase()) {
    if (/[aeiouy]/.test(ch)) {
      if (!cur) cur = { len: 0 };
      cur.len++;
    } else if (ch === " ") {
      if (cur) syllables.push(cur);
      cur = null;
      syllables.push({ pause: 0.1 });
    } else if (/[.,!?;:]/.test(ch)) {
      if (cur) syllables.push(cur);
      cur = null;
      syllables.push({ pause: 0.22 });
    } else if (/[a-z]/.test(ch) && cur) {
      cur.len += 0.5;
    }
  }
  if (cur) syllables.push(cur);

  for (const s of syllables) {
    if (s.pause) {
      push(Math.floor(s.pause * SR), () => 0);
      continue;
    }
    const dur = 0.09 + 0.04 * Math.min(s.len ?? 1, 3);
    const n = Math.floor(dur * SR);
    const f0 = 150 + 25 * Math.sin((samples.length / SR) * 3.1);
    push(n, (t) => {
      const env = Math.min(1, t / 0.02) * Math.min(1, (dur - t) / 0.04);
      let v = 0;
      for (let k = 1; k <= 5; k++) v += Math.sin(2 * Math.PI * f0 * k * t) / (k * 1.3);
      return 0.3 * env * (v / 1.6);
    });
  }

  const data = Buffer.alloc(samples.length * 2);
  samples.forEach((v, i) => data.writeInt16LE(Math.max(-1, Math.min(1, v)) * 32767, i * 2));
  const h = Buffer.alloc(44);
  h.write("RIFF", 0);
  h.writeUInt32LE(36 + data.length, 4);
  h.write("WAVE", 8);
  h.write("fmt ", 12);
  h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20);
  h.writeUInt16LE(1, 22);
  h.writeUInt32LE(SR, 24);
  h.writeUInt32LE(SR * 2, 28);
  h.writeUInt16LE(2, 32);
  h.writeUInt16LE(16, 34);
  h.write("data", 36);
  h.writeUInt32LE(data.length, 40);
  return Buffer.concat([h, data]);
}

export function wavDurationSec(wav) {
  return (wav.length - 44) / (SR * 2);
}
