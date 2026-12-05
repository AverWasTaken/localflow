// Voz speech-to-text sidecar for LocalFlow (experimental).
//
// Runs Desert Ant Labs' Voz (Parakeet TDT 0.6B v3) through the official @desert-ant-labs/voz SDK on
// onnxruntime-node. The weights are only ever loaded through that SDK (Desert Ant's license terms).
//
// Protocol: JSON lines. stdout carries protocol messages only; everything else goes to stderr.
//   out  {"ev":"download","fraction":0.42}             while the model bundle downloads (first start)
//   out  {"ev":"ready","ep":"dml","load_ms":1234,"tried":[...]}
//   out  {"ev":"error","message":"..."}                load failed (the process then exits 1)
//   in   {"cmd":"transcribe","id":1,"audio":"<base64 float32 LE, 16 kHz mono>"}
//   out  {"ev":"result","id":1,"text":"...","words":[["the",0.08,0.24],...],"ms":123,"duration":2.5,"ep":"dml"}
//   out  {"ev":"failed","id":1,"message":"..."}       one transcription failed; the server keeps running
//   in   {"cmd":"quit"}
//
// Execution provider: --ep <auto|dml|webgpu|cpu> (or env VOZ_EP). "auto" tries DirectML, then WebGPU, then CPU and
// reports the one that loaded. An API key, if one is ever needed, is read from env DESERT_ANT_API_KEY.
import readline from "node:readline";
import { Voz, DesertAnt } from "@desert-ant-labs/voz";
import * as ort from "onnxruntime-node";

console.log = console.error;          // keep stdout for the protocol even if a library logs
console.info = console.error;
console.debug = console.error;

const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");
const arg = (name) => {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : undefined;
};

const wanted = (arg("--ep") || process.env.VOZ_EP || "auto").toLowerCase();
const order = wanted === "auto" ? ["dml", "webgpu", "cpu"] : [wanted];

async function load() {
  if (process.env.DESERT_ANT_API_KEY) DesertAnt.configure({ apiKey: process.env.DESERT_ANT_API_KEY });
  const tried = [];
  let lastErr;
  let lastFrac = -1;
  for (const ep of order) {
    const t0 = performance.now();
    try {
      const voz = await Voz.load({
        ort, ep,
        onProgress: (f) => {
          if (f - lastFrac >= 0.05 || f >= 1) { lastFrac = f; send({ ev: "download", fraction: f }); }
        },
      });
      // A provider can create its sessions and still fail on the first run: prove it with a short clip.
      const probe = new Float32Array(16000);
      for (let i = 0; i < probe.length; i++) probe[i] = Math.sin(i / 8) * 0.01;
      await voz.transcribe(probe, { sampleRate: 16000 });
      const loadMs = Math.round(performance.now() - t0);
      console.error(`voz: loaded on ${ep} in ${loadMs} ms`);
      return { voz, ep, loadMs, tried };
    } catch (e) {
      const msg = `${e?.name || "Error"}: ${e?.message || e}`;
      console.error(`voz: ${ep} failed: ${msg}`);
      tried.push({ ep, error: msg.slice(0, 500) });
      lastErr = e;
    }
  }
  throw Object.assign(new Error(tried.map((t) => `${t.ep}: ${t.error}`).join(" | ") || String(lastErr)),
                      { tried });
}

let state;
try {
  state = await load();
  send({ ev: "ready", ep: state.ep, load_ms: state.loadMs, tried: state.tried });
} catch (e) {
  send({ ev: "error", message: e.message, tried: e.tried || [] });
  process.exit(1);
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let chain = Promise.resolve();       // one transcription at a time, in arrival order
rl.on("line", (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
  } catch (e) {
    send({ ev: "failed", id: null, message: `bad request: ${e.message}` });
    return;
  }
  if (req.cmd === "quit") {
    chain.finally(() => process.exit(0));
    return;
  }
  if (req.cmd !== "transcribe") {
    send({ ev: "failed", id: req.id ?? null, message: `unknown cmd ${req.cmd}` });
    return;
  }
  chain = chain.then(async () => {
    try {
      const buf = Buffer.from(req.audio || "", "base64");
      const samples = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
      const t0 = performance.now();
      const r = await state.voz.transcribe(samples, { sampleRate: 16000 });
      const ms = Math.round(performance.now() - t0);
      send({
        ev: "result", id: req.id, text: r.text || "", ms, duration: r.duration, ep: state.ep,
        words: (r.words || []).map((w) => [w.text, w.start, w.end]),
      });
    } catch (e) {
      send({ ev: "failed", id: req.id, message: `${e?.name || "Error"}: ${e?.message || e}` });
    }
  });
});
rl.on("close", () => chain.finally(() => process.exit(0)));
