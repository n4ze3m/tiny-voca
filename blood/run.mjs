import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readGGUF, TinyVoca } from "../js/tiny-voca.js";
import { fromGGUF } from "../js/dizione/engine.js";
import { utterancesOf, limited, wav } from "../js/text.js";

const [path, voice, output, ...words] = process.argv.slice(2);
if (!path || (voice && (!["M2", "F2"].includes(voice) || !words.length))) {
  throw Error("Usage: node run.mjs model.gguf [F2|M2 out.wav text]");
}
const file = readGGUF(new Uint8Array(readFileSync(path)).buffer);
const v = new TinyVoca(file);
const expected = { channels: 192, heads: 4, encoder_layers: 4, prosody_layers: 2, acoustic_layers: 5,
  predictor_channels: 128, sample_rate: 24000, hop: 256, synth_fft: 512, noise_fft: 256,
  synth_hop: 128, noise_hop: 64, cep_causal: 80, cep_anti: 16, noise_cep: 32,
  pitch_reference_hz: 200, f0_min: 50, f0_max: 600, harmonic_limit: 0.47 };
for (const [name, value] of Object.entries(expected)) {
  if (v.config[name] !== value) throw Error("Unsupported model setting: " + name);
}

// Length-prefixed little-endian float32 tensors, then the batch of requests.
function packed(batch, runs) {
  const chunks = [];
  function append(data, size = data.length) {
    const header = Buffer.alloc(4);
    header.writeUInt32LE(size);
    chunks.push(header, data);
  }
  const tensor = x => append(Buffer.from(x.buffer, x.byteOffset, x.byteLength), x.length);
  function layer(l) {
    tensor(l.weight);
    tensor(l.bias);
  }
  function stack(s) {
    for (const b of s.blocks) [b.norm1, b.qkv, b.out, b.norm2, b.depthwise, b.expand, b.project].forEach(layer);
    layer(s.norm);
  }
  [v.tokens, v.stress, v.voiceRows, v.frameVoices].forEach(tensor);
  stack(v.encoder);
  const d = v.duration;
  [d.conv1, d.norm1, d.conv2, d.norm2, d.out, v.framePosition].forEach(layer);
  stack(v.prosodyStack);
  [v.prosodyHead, v.prosodyProjection].forEach(layer);
  stack(v.acousticStack);
  [v.harmonic, v.noise].forEach(layer);
  chunks.push(Buffer.from([runs]));
  for (const { ids, stress, voice, seed } of batch) {
    const data = Buffer.alloc(5 + 3 * ids.length);
    data[0] = v.voices.indexOf(voice);
    data.writeUInt32LE(seed, 1);
    ids.forEach((id, i) => {
      data.set([id, stress[i], v.isPause[id] ? 1 : v.isVowel[id] ? 2 : 0], 5 + 3 * i);
    });
    append(data);
  }
  return Buffer.concat(chunks);
}

function blood(batch, runs) {
  const dir = mkdtempSync(join(tmpdir(), "voca-"));
  try {
    const input = join(dir, "input"), out = join(dir, "audio");
    writeFileSync(input, packed(batch, runs));
    const times = execFileSync("./synth", [input, out], { encoding: "utf8" }).trim().split(/\s+/).map(Number);
    const bytes = readFileSync(out);
    let pos = 0;
    return batch.map((_, i) => {
      const count = bytes.readUInt32LE(pos);
      pos += 4;
      const audio = new Float32Array(bytes.buffer, bytes.byteOffset + pos, count);
      pos += count * 4;
      return { audio, times: times.slice(i * runs, (i + 1) * runs).map(ns => ns / 1e9) };
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

if (voice) {
  const phonemizer = await fromGGUF(file);
  const batch = utterancesOf(words.join(" "), phonemizer, v.config.max_tokens - 12)
    .map(({ ids, stress }, seed) => ({ ids, stress, seed, voice }));
  const chunks = blood(batch, 1);
  const audio = new Float32Array(chunks.reduce((n, c) => n + c.audio.length, 0));
  chunks.reduce((i, c) => (audio.set(c.audio, i), i + c.audio.length), 0);
  writeFileSync(output, new Uint8Array(wav(limited(audio), 24000)));
} else {
  const sentences = JSON.parse(readFileSync(new URL("../js/test/sentences.json", import.meta.url)));
  const cases = sentences.flatMap(s => v.voices.map(voice => ({ ...s, voice, seed: 0 })));
  const runs = 3;
  const median = xs => xs.sort((a, b) => a - b)[1];
  const js = c => v.synthesize(c.ids, c.stress, c).audio;
  const results = blood([cases[0], ...cases], runs).slice(1);
  for (let i = 0; i < runs; i++) js(cases[0]);
  let samples = 0, peak = 0, square = 0, native = 0, node = 0;
  for (const [i, c] of cases.entries()) {
    const { audio, times } = results[i];
    let reference;
    const timings = Array.from({ length: runs }, () => {
      const start = performance.now();
      reference = js(c);
      return (performance.now() - start) / 1000;
    });
    if (audio.length !== reference.length) throw Error("Length mismatch at " + i);
    for (let j = 0; j < audio.length; j++) {
      const error = Math.abs(reference[j] - audio[j]);
      peak = Math.max(peak, error);
      square += error * error;
    }
    samples += audio.length;
    native += median(times);
    node += median(timings);
    console.log(i, c.voice, audio.length, "samples, Blood", times[1].toFixed(4), "s, JS", timings[1].toFixed(4), "s");
  }
  const seconds = samples / 24000;
  console.log({ samples, seconds, native, node, bloodRealtime: seconds / native, jsRealtime: seconds / node,
    speedup: node / native, peak, rms: Math.sqrt(square / samples) });
  if (!(peak < 0.001)) throw Error("Waveform mismatch");
}
