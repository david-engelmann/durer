import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  SIMULATOR_PRESETS,
  evaluateGate,
  generateLeanSnippet
} from "../../web/src/lib/gateMath.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const FORMAL_LEAN = path.join(REPO_ROOT, "formal_lean");

const passing = SIMULATOR_PRESETS.filter((p) => evaluateGate(p.input).promote);
if (passing.length === 0) {
  throw new Error("Expected at least one passing simulator preset");
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "durer-sim-lean-"));
try {
  for (const preset of passing) {
    const res = evaluateGate(preset.input);
    const leanSrc = generateLeanSnippet(res);
    const leanFile = path.join(tmpDir, `${preset.id.replace(/[^a-zA-Z0-9_-]/g, "_")}.lean`);
    fs.writeFileSync(leanFile, leanSrc + "\n", "utf8");
    console.log(`Checking simulator preset Lean code: ${preset.id}`);
    execFileSync("lake", ["env", "lean", leanFile], {
      cwd: FORMAL_LEAN,
      stdio: "inherit"
    });
  }
  console.log(`SIMULATOR_LEAN_OK: ${passing.length} passing presets compiled cleanly`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
