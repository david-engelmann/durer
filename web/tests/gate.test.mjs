import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  DRIFT_REGIMES,
  SIMULATOR_PRESETS,
  computeWinLossBounds,
  evaluateGate,
  generateLeanSnippet,
  generateReceiptJson,
  toLeanRat
} from "../src/lib/gateMath.js";

const WEB_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function walkFiles(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "node_modules" || entry.name === ".wrangler") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(full, out);
    } else {
      out.push(full);
    }
  }
  return out;
}

test("toLeanRat emits exact rational literals", () => {
  assert.equal(toLeanRat(0.068, 1000), "68 / 1000");
  assert.equal(toLeanRat(0.205, 1000), "205 / 1000");
  assert.equal(toLeanRat(0.0322, 10000), "322 / 10000");
});

test("all 5 campaign presets match expected verdicts and metrics", () => {
  assert.equal(SIMULATOR_PRESETS.length, 5);
  const byId = Object.fromEntries(SIMULATOR_PRESETS.map((p) => [p.id, p]));

  const qwen8b = evaluateGate(byId["qwen3-8b-open-v1"].input);
  assert.equal(qwen8b.promote, true);
  assert.equal(qwen8b.deltaPts, 77.2);
  assert.ok(qwen8b.pairedZ > 41 && qwen8b.pairedZ < 41.3);
  assert.ok(Math.abs(qwen8b.deltaPerTv - 2397.5) < 2);
  assert.ok(qwen8b.pinskerLooseness > 11.7 && qwen8b.pinskerLooseness < 12.0);

  const finalExam = evaluateGate(byId["qwen3-1.7b-final-exam"].input);
  assert.equal(finalExam.promote, true);
  assert.equal(finalExam.deltaPts, 5.41);
  assert.ok(Math.abs(finalExam.pairedZ - 6.723) < 0.01);
  assert.ok(Math.abs(finalExam.pinskerBound - 0.3875) < 0.001);
  assert.ok(Math.abs(finalExam.pinskerLooseness - 8.02) < 0.05);

  const rescueVeto = evaluateGate(byId["r4-rescue-pr055-veto"].input);
  assert.equal(rescueVeto.promote, false);
  assert.ok(rescueVeto.vetoReasons.some((r) => r.includes("roundTv")));
  assert.ok(rescueVeto.vetoReasons.some((r) => r.includes("Paired significance")));

  const sftVeto = evaluateGate(byId["sft-25-step-veto"].input);
  assert.equal(sftVeto.promote, false);
  assert.ok(sftVeto.vetoReasons.some((r) => r.includes("anchorKl")));
  assert.ok(sftVeto.vetoReasons.some((r) => r.includes("roundTv")));

  const ministral = evaluateGate(byId["ministral-3-3b-rescue"].input);
  assert.equal(ministral.promote, true);
  assert.equal(ministral.deltaPts, 28.6);
  assert.ok(Math.abs(ministral.pairedZ - 14.15) < 0.05);
});

test("switching SFT 25-step preset from rlvr to sft regime authorizes commit", () => {
  const sftPreset = SIMULATOR_PRESETS.find((p) => p.id === "sft-25-step-veto");
  const asSft = evaluateGate({ ...sftPreset.input, regime: "sft" });
  assert.equal(asSft.promote, true);
  assert.equal(DRIFT_REGIMES.rlvr.perRoundTvCap, 0.068);
  assert.equal(DRIFT_REGIMES.rlvr.totalTvCap, 0.205);
  assert.equal(DRIFT_REGIMES.rlvr.klCap, 0.430336);
});

test("Lean 4.36.0 codegen and canonical receipt JSON reflect PASS and VETO states", () => {
  const passPreset = SIMULATOR_PRESETS.find((p) => p.id === "qwen3-8b-open-v1");
  const passRes = evaluateGate(passPreset.input);
  const passLean = generateLeanSnippet(passRes);
  assert.ok(passLean.includes("VERDICT: PROMOTE"));
  assert.ok(passLean.includes("SafeMeasuredTVCommit CurrentEnvelope SimulatorCandidate"));
  assert.ok(!passLean.includes("def CandidateMetrics"));
  assert.ok(passLean.includes("by norm_num"));

  const passReceipt = JSON.parse(generateReceiptJson(passRes));
  assert.equal(passReceipt.schema, "durer-adapter-receipt-v1");
  assert.equal(passReceipt.promote, true);
  assert.deepEqual(passReceipt.replay_kernels, [
    "lean4_official",
    "lean4lean",
    "con-ron",
    "nanoda_bin"
  ]);

  const vetoPreset = SIMULATOR_PRESETS.find((p) => p.id === "r4-rescue-pr055-veto");
  const vetoRes = evaluateGate(vetoPreset.input);
  const vetoLean = generateLeanSnippet(vetoRes);
  assert.ok(vetoLean.includes("VERDICT: VETO"));
  assert.ok(vetoLean.includes("Cannot prove SafeMeasuredTVCommit"));
  const vetoReceipt = JSON.parse(generateReceiptJson(vetoRes));
  assert.equal(vetoReceipt.promote, false);
  assert.ok(vetoReceipt.veto_reasons.length >= 2);
});

test("candidate accuracy is coupled to baseAcc, wins, losses, and n with strict clamping", () => {
  const passPreset = SIMULATOR_PRESETS.find((p) => p.id === "qwen3-8b-open-v1");
  // Setting baseAcc=100 clamps wins=0 so a 100%->0% drop cannot be promoted (#26).
  const impossible = evaluateGate({ ...passPreset.input, baseAcc: 100, candAcc: 0 });
  assert.equal(impossible.summary.wins, 0);
  assert.equal(impossible.summary.candAcc, 100);
  assert.equal(impossible.promote, false);

  // Oversized wins/losses clamp strictly to maxWins/maxLosses so wins + losses <= n.
  const bounds = computeWinLossBounds(40, 500);
  assert.equal(bounds.maxWins, 300);
  assert.equal(bounds.maxLosses, 200);
  assert.equal(bounds.maxWins + bounds.maxLosses, 500);
  const clamped = evaluateGate({ ...passPreset.input, baseAcc: 40, n: 500, wins: 600, losses: 500 });
  assert.equal(clamped.summary.wins, 300);
  assert.equal(clamped.summary.losses, 200);
  assert.ok(clamped.summary.wins + clamped.summary.losses <= clamped.summary.n);
  assert.equal(clamped.summary.candAcc, 60);
});

test("zero external CDNs and strictly ASCII Durer across web source and dist", () => {
  const bannedCdn = /(fonts\.googleapis\.com|fonts\.gstatic\.com|unpkg\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)/i;
  const bannedUmlaut = /[\u00fc\u00dc]|&uuml;|&Uuml;/;
  const textExts = new Set([".ts", ".tsx", ".js", ".mjs", ".css", ".html", ".svg", ".json", ".jsonc"]);

  const targets = [
    path.join(WEB_ROOT, "index.html"),
    ...walkFiles(path.join(WEB_ROOT, "src")),
    ...walkFiles(path.join(WEB_ROOT, "public")),
    ...walkFiles(path.join(WEB_ROOT, "dist"))
  ];

  for (const file of targets) {
    if (!fs.existsSync(file)) continue;
    if (!textExts.has(path.extname(file))) continue;
    const content = fs.readFileSync(file, "utf8");
    const rel = path.relative(WEB_ROOT, file);
    assert.equal(bannedCdn.test(content), false, `Found banned external CDN reference in ${rel}`);
    assert.equal(bannedUmlaut.test(content), false, `Found non-ASCII Durer umlaut in ${rel}`);
  }
});

test("static assets and og-image.png exist with valid PNG header", () => {
  const ogPath = path.join(WEB_ROOT, "public", "og-image.png");
  assert.equal(fs.existsSync(ogPath), true, "web/public/og-image.png must exist");
  const buf = fs.readFileSync(ogPath);
  assert.ok(buf.length > 1000, "og-image.png should be a non-trivial image");
  // PNG signature + IHDR width/height check (1200x630)
  assert.equal(buf.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  const width = buf.readUInt32BE(16);
  const height = buf.readUInt32BE(20);
  assert.equal(width, 1200, "og-image.png width must be 1200");
  assert.equal(height, 630, "og-image.png height must be 630");
});
