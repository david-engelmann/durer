"""Real Lean 4 tactic and comparator backends (`P1-10`)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from durer.prover_agent.static_gate import audit_comparator_config, audit_solution_source

_PINNED_PANTOGRAPH = (
    'pip install "pantograph @ git+https://github.com/lenianiva/PyPantograph'
    '@a098035e29f7910a627b8440145b51246ec38484"'
)
_DEPENDS_RE = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]\s*$")
_THEOREM_RE = re.compile(r"(?m)^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
_NS_RE = re.compile(r"(?m)^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)\b")


def find_lake_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate `lake` executable on PATH or under `$HOME/.elan/bin`."""
    if explicit is not None:
        cand = Path(explicit)
        return cand if cand.is_file() else None
    env_hit = shutil.which("lake")
    if env_hit:
        return Path(env_hit)
    elan_hit = Path.home() / ".elan" / "bin" / "lake"
    return elan_hit if elan_hit.is_file() else None


class SubprocessLeanTacticEnv:
    """`LeanTacticEnv` backed by `lake env lean` in a pinned Lean project directory."""

    def __init__(
        self,
        project_dir: str | Path | None = None,
        *,
        lake_bin: str | Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.project_dir = (
            Path(project_dir)
            if project_dir is not None
            else Path(__file__).resolve().parents[2] / "formal_lean"
        )
        self.lake_bin = find_lake_binary(lake_bin)
        self.timeout_s = float(timeout_s)

    def is_available(self) -> bool:
        """Return True iff `lake` exists and `project_dir/lean-toolchain` is present."""
        return self.lake_bin is not None and (self.project_dir / "lean-toolchain").is_file()

    def check_proof(self, theorem_name: str, proof_script: str) -> tuple[bool, str | None]:
        """Static-gate and compile `proof_script` via `lake env lean`."""
        _ = theorem_name
        static = audit_solution_source(proof_script)
        if not static.passed:
            return False, f"static_gate_rejected: {','.join(static.violations)}"

        if self.lake_bin is None:
            return False, "lake binary not found (install elan or pass lake_bin)"
        if not self.project_dir.is_dir():
            return False, f"Lean project directory not found: {self.project_dir}"

        env = dict(os.environ)
        env["PATH"] = f"{self.lake_bin.parent}:{env.get('PATH', '')}"

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lean",
            dir=self.project_dir,
            encoding="utf-8",
            delete=True,
        ) as tmp:
            tmp.write(proof_script)
            if not proof_script.endswith("\n"):
                tmp.write("\n")
            tmp.flush()
            try:
                proc = subprocess.run(
                    [str(self.lake_bin), "env", "lean", tmp.name],
                    cwd=self.project_dir,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"lake env lean timed out after {self.timeout_s:.1f}s"

        combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        if proc.returncode != 0:
            return False, combined or f"lake env lean exited {proc.returncode}"
        if "declaration uses 'sorry'" in combined:
            return False, combined
        return True, None


class SubprocessComparatorRunner:
    """`ComparatorRunner` enforcing comparator.json, static gate, Lean build, and axioms."""

    def __init__(
        self,
        project_dir: str | Path | None = None,
        *,
        lake_bin: str | Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.project_dir = (
            Path(project_dir)
            if project_dir is not None
            else Path(__file__).resolve().parents[2] / "formal_lean"
        )
        self.env = SubprocessLeanTacticEnv(
            self.project_dir,
            lake_bin=lake_bin,
            timeout_s=timeout_s,
        )

    def verify_solution(self, comparator_config: Path, solution_source: str) -> tuple[bool, str]:
        """Run comparator.json audit, static source audit, Lean check, and axiom filter."""
        comp_audit = audit_comparator_config(comparator_config)
        if not comp_audit.passed:
            return False, f"comparator audit failed: {comp_audit.violations}"

        static = audit_solution_source(solution_source)
        if not static.passed:
            return False, f"static gate failed: {static.violations}"

        cfg = json.loads(comparator_config.read_text(encoding="utf-8"))
        permitted = set(cfg.get("permitted_axioms", []))
        forbidden = set(cfg.get("forbidden_axioms", []))

        ns_match = _NS_RE.search(solution_source)
        ns_prefix = f"{ns_match.group(1)}." if ns_match else ""
        thm_names = [f"{ns_prefix}{m.group(1)}" for m in _THEOREM_RE.finditer(solution_source)]
        # Close namespace if opened before printing full theorem names.
        augmented = solution_source
        if ns_match and thm_names and f"end {ns_match.group(1)}" in solution_source:
            augmented = (
                solution_source.rstrip()
                + "\n"
                + "\n".join(f"#print axioms {t}" for t in thm_names)
                + "\n"
            )

        lake_bin = self.env.lake_bin
        if lake_bin is None:
            return False, "lake binary not found"

        env = dict(os.environ)
        env["PATH"] = f"{lake_bin.parent}:{env.get('PATH', '')}"

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lean",
            dir=self.project_dir,
            encoding="utf-8",
            delete=True,
        ) as tmp:
            tmp.write(augmented)
            tmp.flush()
            try:
                proc = subprocess.run(
                    [str(lake_bin), "env", "lean", tmp.name],
                    cwd=self.project_dir,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=self.env.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"lake env lean timed out after {self.env.timeout_s:.1f}s"

        if proc.returncode != 0:
            msg = (proc.stdout + "\n" + proc.stderr).strip()
            return False, msg or f"lake env lean exited {proc.returncode}"
        if "declaration uses 'sorry'" in proc.stdout or "sorryAx" in proc.stdout:
            return False, proc.stdout.strip()

        for line in proc.stdout.splitlines():
            m = _DEPENDS_RE.match(line.strip())
            if m:
                used = [ax.strip() for ax in m.group(2).split(",") if ax.strip()]
                disallowed = [ax for ax in used if ax in forbidden or ax not in permitted]
                if disallowed:
                    return False, f"disallowed axioms for {m.group(1)}: {disallowed}"

        return True, "ok"


class PantographLeanTacticEnv:
    """Optional `LeanTacticEnv` wrapper around `lenianiva/PyPantograph` REPL server."""

    def __init__(
        self,
        project_dir: str | Path | None = None,
        *,
        imports: tuple[str, ...] = ("DurerVerify",),
    ) -> None:
        self.project_dir = (
            Path(project_dir)
            if project_dir is not None
            else Path(__file__).resolve().parents[2] / "formal_lean"
        )
        self.imports = imports
        self._server: Any = None

    def _ensure_server(self) -> Any:
        if self._server is not None:
            return self._server
        try:
            from pantograph.server import Server  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PyPantograph is optional and not installed. Install pinned commit via: "
                f"{_PINNED_PANTOGRAPH}"
            ) from exc
        self._server = Server(
            imports=list(self.imports),
            project_path=str(self.project_dir),
        )
        return self._server

    def check_proof(self, theorem_name: str, proof_script: str) -> tuple[bool, str | None]:
        """Static-gate and validate `proof_script` via Pantograph goal/tactic server."""
        _ = theorem_name
        static = audit_solution_source(proof_script)
        if not static.passed:
            return False, f"static_gate_rejected: {','.join(static.violations)}"
        server = self._ensure_server()
        try:
            units = server.load_sorry(proof_script)
            if any("sorry" in str(u).lower() for u in units):
                return False, "proof contains sorry"
            return True, None
        except Exception as exc:
            return False, str(exc)
