// Voz speech-to-text sidecar for LocalFlow.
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
// Options:
//   --ep <auto|dml|webgpu|cpu>  (or env VOZ_EP). "auto" tries DirectML, then WebGPU, then CPU and reports the one
//                               that loaded.
//   --state <file>              JSON file that keeps the SDK's install ID and license between starts. Without it the
//                               SDK keeps them in memory only and every start looks like a new install.
//   --prefetch                  download the model if needed, load it, run the probe, print the ready line, exit 0.
//
// The model bundle is cached under DAL_CACHE_ROOT (LocalFlow sets it to <app>\models\voz).
// API key (production use): env DESERT_ANT_API_KEY, else api-key.txt next to this script (written by the release
// build, never committed). With a key the SDK checks its license with Desert Ant on model load (about once a month);
// that request carries the install ID, app ID, model and SDK versions and platform, never audio or text.
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import { Voz, DesertAnt } from "@desert-ant-labs/voz";
import * as ort from "onnxruntime-node";

console.log = console.error;          // keep stdout for the protocol even if a library logs
console.info = console.error;
console.debug = console.error;

const HERE = path.dirname(fileURLToPath(import.meta.url));
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");
const arg = (name) => {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : undefined;
};
const prefetch = process.argv.includes("--prefetch");

// App identity reported in the license check.
process.env.DAL_APP_ID ||= "LocalFlow";
globalThis.__dalAppId ||= process.env.DAL_APP_ID;

function apiKey() {
  const env = (process.env.DESERT_ANT_API_KEY || "").trim();
  if (env) return env;
  try {
    return fs.readFileSync(path.join(HERE, "api-key.txt"), "utf8").trim();
  } catch {
    return "";
  }
}

// File-backed store for the SDK's install ID and license (it calls getItem/setItem synchronously with string
// values). Written to a temporary file and renamed so a crash never leaves a half-written file.
function usageStore(file) {
  let data = {};
  try {
    const parsed = JSON.parse(fs.readFileSync(file, "utf8"));
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) data = parsed;
  } catch {
    // missing or unreadable: start empty
  }
  const save = () => {
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      const tmp = `${file}.${process.pid}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(data));
      fs.renameSync(tmp, file);
    } catch (e) {
      console.error(`voz: could not save state to ${file}: ${e?.message || e}`);
    }
  };
  return {
    getItem(key) {
      return Object.prototype.hasOwnProperty.call(data, key) ? String(data[key]) : null;
    },
    setItem(key, value) {
      data[key] = String(value);
      save();
    },
    removeItem(key) {
      if (Object.prototype.hasOwnProperty.call(data, key)) {
        delete data[key];
        save();
      }
    },
  };
}

const stateFile = arg("--state");
if (stateFile) globalThis.__dalUsageStore = usageStore(stateFile);

const wanted = (arg("--ep") || process.env.VOZ_EP || "auto").toLowerCase();
const order = wanted === "auto" ? ["dml", "webgpu", "cpu"] : [wanted];

async function load() {
  const key = apiKey();
  if (key) DesertAnt.configure({ apiKey: key });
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
  if (prefetch) process.exit(0);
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
