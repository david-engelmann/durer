"""PyTorch MPS/CPU TinyLoRA adapter implementation matching NumPy SVD reference."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

MAX_TINYLORA_U = 13


class SubstrateRoutingError(ValueError):
    """Raised when a substrate is routed to an empirically invalid training regime."""


def validate_tinylora_regime(regime: str) -> None:
    """Enforce empirical constraint #1: TinyLoRA (`u=1..13`) is strictly verifiable-RL-only."""
    if regime != "verifiable_rl":
        raise SubstrateRoutingError(
            f"TinyLoRA is restricted to 'verifiable_rl' (got {regime!r}); "
            "SFT and noisy open-ended reward models require larger parameter budgets."
        )


if TYPE_CHECKING:
    import torch

DEFAULT_TINYLORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _set_submodule(root: Any, dotted_name: str, new_module: Any) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _make_tinylora_linear_class() -> type[Any]:
    import torch
    import torch.nn as nn

    class _TinyLoRALinear(nn.Module):
        """Frozen Linear wrapped with shared scalar vector `v` over frozen SVD bases."""

        def __init__(
            self,
            base: nn.Linear,
            us: torch.Tensor,
            vt: torch.Tensor,
            proj: torch.Tensor,
            v: nn.Parameter,
        ) -> None:
            super().__init__()
            self.base = base
            self.register_buffer("us", us, persistent=False)
            self.register_buffer("vt", vt, persistent=False)
            self.register_buffer("proj", proj, persistent=False)
            self.v = v
            self.enabled = True

        def delta_weight(self) -> torch.Tensor:
            """Materialize dense delta matrix `U_r Sigma_r (sum_i v_i P_i) V_r^T` in float32."""
            core = torch.einsum("u,uij->ij", self.v, self.proj)
            return (self.us @ core) @ self.vt

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            if not self.enabled:
                return y
            core = torch.einsum("u,uij->ij", self.v, self.proj)
            x_f = x.float()
            delta_out = ((x_f @ self.vt.t()) @ core.t()) @ self.us.t()
            return y + delta_out.to(y.dtype)

    return _TinyLoRALinear


_TINYLORA_LINEAR_CLS: type[Any] | None = None


def TinyLoRALinear(  # noqa: N802
    base: Any,
    us: Any,
    vt: Any,
    proj: Any,
    v: Any,
) -> Any:
    """Wrap `base` in `TinyLoRALinear` while keeping the `torch` import lazy."""
    global _TINYLORA_LINEAR_CLS
    if _TINYLORA_LINEAR_CLS is None:
        _TINYLORA_LINEAR_CLS = _make_tinylora_linear_class()
    return _TINYLORA_LINEAR_CLS(base=base, us=us, vt=vt, proj=proj, v=v)


class TinyLoRAModel:
    """Global shared-vector TinyLoRA adapter attached to a PyTorch causal LM."""

    def __init__(
        self,
        *,
        model: Any,
        model_id: str,
        u: int,
        rank: int,
        seed: int,
        targets: tuple[str, ...],
        v: torch.nn.Parameter,
        modules: dict[str, Any],
    ) -> None:
        self.model = model
        self.model_id = model_id
        self.u = u
        self.rank = rank
        self.seed = seed
        self.targets = targets
        self.v = v
        self.modules = modules

    @classmethod
    def attach(
        cls,
        model: Any,
        *,
        u: int = 13,
        rank: int = 8,
        seed: int = 0,
        targets: Sequence[str] = DEFAULT_TINYLORA_TARGETS,
        svd_cache_dir: str | Path = Path("models/svd_cache"),
        model_id: str = "model",
    ) -> TinyLoRAModel:
        """Freeze `model`, load/compute truncated SVD factors, and attach TinyLoRA modules."""
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file, save_file

        validate_tinylora_regime("verifiable_rl")
        if not (1 <= u <= MAX_TINYLORA_U):
            raise ValueError(f"u must be in [1, {MAX_TINYLORA_U}], got {u}")

        target_set = tuple(targets)
        for p in model.parameters():
            p.requires_grad_(False)

        matched: list[tuple[str, nn.Linear]] = []
        for name, mod in sorted(model.named_modules(), key=lambda item: item[0]):
            leaf = name.rsplit(".", 1)[-1]
            if isinstance(mod, nn.Linear) and leaf in target_set:
                matched.append((name, mod))

        if not matched:
            raise ValueError(f"No nn.Linear modules matched targets {target_set!r}")

        cache_root = Path(svd_cache_dir)
        cache_path = cache_root / f"{model_id.replace('/', '__')}-r{rank}.safetensors"
        cached: dict[str, torch.Tensor] = {}
        needed_keys = {f"{name}::us" for name, _ in matched} | {
            f"{name}::vt" for name, _ in matched
        }
        if cache_path.exists():
            loaded = load_file(str(cache_path), device="cpu")
            if needed_keys <= set(loaded.keys()):
                cached = loaded

        if not cached:
            to_save: dict[str, torch.Tensor] = {}
            for name, mod in matched:
                w_cpu = mod.weight.detach().float().cpu()
                u_full, s_full, vt_full = torch.linalg.svd(w_cpu, full_matrices=False)
                eff_rank = min(rank, int(s_full.shape[0]))
                us = (u_full[:, :eff_rank] * s_full[:eff_rank].unsqueeze(0)).contiguous()
                vt = vt_full[:eff_rank, :].contiguous()
                to_save[f"{name}::us"] = us
                to_save[f"{name}::vt"] = vt
            cache_root.mkdir(parents=True, exist_ok=True)
            save_file(to_save, str(cache_path))
            cached = to_save

        first_dev = matched[0][1].weight.device
        shared_v = nn.Parameter(torch.zeros(u, dtype=torch.float32, device=first_dev))
        wrapped: dict[str, Any] = {}

        for mod_idx, (name, base_linear) in enumerate(matched):
            dev = base_linear.weight.device
            us = cached[f"{name}::us"].to(device=dev, dtype=torch.float32)
            vt = cached[f"{name}::vt"].to(device=dev, dtype=torch.float32)
            eff_rank = int(vt.shape[0])
            rng = np.random.default_rng(seed + mod_idx)
            proj_np = (rng.standard_normal((u, eff_rank, eff_rank)) / np.sqrt(eff_rank)).astype(
                np.float32
            )
            proj = torch.from_numpy(proj_np).to(device=dev, dtype=torch.float32)
            wrapper = TinyLoRALinear(base=base_linear, us=us, vt=vt, proj=proj, v=shared_v)
            _set_submodule(model, name, wrapper)
            wrapped[name] = wrapper

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[tinylora] attached {len(wrapped)} modules, trainable_params={trainable} "
            f"(u={u}, payload_bf16={2 * u}B)"
        )
        return cls(
            model=model,
            model_id=model_id,
            u=u,
            rank=rank,
            seed=seed,
            targets=target_set,
            v=shared_v,
            modules=wrapped,
        )

    def parameters(self) -> list[torch.nn.Parameter]:
        """Return trainable parameter list containing only global scalar vector `v`."""
        return [self.v]

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable TinyLoRA deltas across all wrapped layers."""
        for mod in self.modules.values():
            mod.enabled = enabled

    def v_norm(self) -> float:
        """Return L2 norm of the global scalar vector `v`."""
        return float(self.v.detach().float().norm().item())

    def save(self, path: str | Path) -> Path:
        """Save TinyLoRA configuration and `v` scalars to `<path>/tinylora.json`."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "tinylora.json"
        payload = {
            "model_id": self.model_id,
            "u": self.u,
            "rank": self.rank,
            "seed": self.seed,
            "targets": list(self.targets),
            "v": [float(x) for x in self.v.detach().cpu().tolist()],
            "payload_bytes_bf16": 2 * self.u,
        }
        out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_file

    @classmethod
    def load(
        cls,
        model: Any,
        path: str | Path,
        *,
        svd_cache_dir: str | Path = Path("models/svd_cache"),
    ) -> TinyLoRAModel:
        """Load saved TinyLoRA scalars from `<path>/tinylora.json` and attach to `model`."""
        import torch

        p = Path(path)
        json_path = p / "tinylora.json" if p.is_dir() else p
        data = json.loads(json_path.read_text(encoding="utf-8"))
        adapter = cls.attach(
            model,
            u=int(data["u"]),
            rank=int(data["rank"]),
            seed=int(data["seed"]),
            targets=tuple(data["targets"]),
            svd_cache_dir=svd_cache_dir,
            model_id=str(data["model_id"]),
        )
        v_tensor = torch.tensor(data["v"], dtype=adapter.v.dtype, device=adapter.v.device)
        adapter.v.data.copy_(v_tensor)
        return adapter
