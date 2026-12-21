"""Build a shareable adapter folder with its evidence and a model card (PR-044, PR-075).

This only writes local files. Uploading to the Hugging Face Hub is a separate, deliberate
step for the owner.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from durer.sync_plugins.adapter_attestation import verify_adapter_directory_receipt

WEIGHT_FILES = ("adapter_model.safetensors", "adapter_config.json")
RECEIPT_FILES = ("attestation.json", "durer.receipt.sig")
EVIDENCE_FILES = ("promotion.json", "Solution.lean", "certificate.json")


def _card(
    *, name: str, base_model: str, promo: dict[str, Any], pubkey: str | None, files: list[str]
) -> str:
    task = promo["task"]
    reference = "its parent adapter" if promo.get("kl_vs_parent") is not None else "the base model"
    rows = [
        ("Test rows", f"{promo['n']:,}"),
        ("Accuracy before", f"{promo['base_acc']:.4f}"),
        ("Accuracy after", f"{promo['cand_acc']:.4f}"),
        ("Rows fixed / broken", f"{promo['discordant_gain']} / {promo['discordant_loss']}"),
        ("Paired z", f"{promo['z']:.2f}"),
        (f"Mean KL from {reference}", f"{promo['anchor_kl']:.6f} nats"),
    ]
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    notes = []
    if task == "text2sql":
        notes.append(
            "302 of the 1,000 test rows behind these numbers can be passed by a query that "
            "ignores the question, so the measured gain is not a clean estimate."
        )
    if "Solution.lean" in files:
        notes.append(
            "`Solution.lean` proves that the measured numbers are under the gate's thresholds. "
            "It proves nothing else about the model."
        )
    notes.append(
        f"The adapter was trained and tested on `{task}` only. Expect no gain on other tasks."
    )
    certificate = " --certificate evidence/certificate.json" if "certificate.json" in files else ""
    verify = (
        f"""
## Check the receipt

```bash
pip install durer
durer verify-receipt --adapter-dir adapter --pubkey {pubkey} \\
  --promotion evidence/promotion.json{certificate}
```
"""
        if pubkey is not None
        else "\nThis adapter has no signed receipt.\n"
    )
    return f"""---
base_model: {base_model}
library_name: peft
license: apache-2.0
tags:
- lora
- durer
- {task}
---

# {name}

A LoRA adapter for `{base_model}`, trained with RL on `{task}` by
[Durer](https://github.com/david-engelmann/durer) and promoted by its paired test.

| Measurement | Value |
| :--- | ---: |
{table}

## Use it

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("{base_model}")
model = PeftModel.from_pretrained(model, "path/to/this/folder/adapter")
```
{verify}
## Limits

{chr(10).join(f"- {n}" for n in notes)}
"""


def build_adapter_package(
    adapter_dir: str | Path,
    evidence_dir: str | Path,
    out_dir: str | Path,
    *,
    name: str,
    pubkey: str | None = None,
) -> dict[str, Any]:
    """Copy a promoted adapter and its evidence to `out_dir` and write the model card.

    `evidence_dir` holds `promotion.json` and optionally the certificate files. An adapter
    the gate did not promote is refused. With `pubkey`, the signed receipt is verified on
    the finished folder, so a package that cannot be checked is never produced.
    """
    adapter, evidence, out = Path(adapter_dir), Path(evidence_dir), Path(out_dir)
    missing = [f for f in WEIGHT_FILES if not (adapter / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{adapter} is not a PEFT adapter folder: missing {missing}")
    promo = json.loads((evidence / "promotion.json").read_text(encoding="utf-8"))
    if promo.get("promote") is not True:
        raise ValueError("The gate did not promote this adapter, so it cannot be packaged")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    if pubkey is not None and not all((adapter / f).is_file() for f in RECEIPT_FILES):
        raise FileNotFoundError(f"{adapter} has no signed receipt to verify")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))

    # The receipt covers every file of the adapter folder, so it is copied whole and
    # nothing is added to it. The card and the evidence sit next to it.
    shutil.copytree(adapter, out / "adapter", ignore=shutil.ignore_patterns(".DS_Store"))
    (out / "evidence").mkdir()
    files = [f for f in EVIDENCE_FILES if (evidence / f).is_file()]
    for file in files:
        shutil.copy2(evidence / file, out / "evidence" / file)
    card = _card(
        name=name,
        base_model=str(config["base_model_name_or_path"]),
        promo=promo,
        pubkey=pubkey,
        files=files,
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    # PR-075: Emit multi-LoRA serving configs for vLLM and Ray Serve LLM beside adapter/evidence.
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name.lower()).strip("-")
    slug = slug or "durer-adapter"
    base_model = str(config["base_model_name_or_path"])
    serving_dir = out / "serving"
    serving_dir.mkdir()
    vllm_cfg = {
        "schema": "durer-vllm-multilora-v1",
        "base_model": base_model,
        "lora_name": slug,
        "lora_path": "adapter",
        "model_ref": f"{base_model}:{slug}",
        "cli_args": [
            base_model,
            "--enable-lora",
            "--lora-modules",
            f"{slug}=./adapter",
        ],
        "receipt_present": all((out / "adapter" / f).is_file() for f in RECEIPT_FILES),
        "eval_cone_blake3": promo.get("eval_cone_blake3"),
        "resolver_entrypoint": "durer.sync_plugins.vllm_lora_receipt_resolver",
    }
    (serving_dir / "vllm_multilora.json").write_text(
        json.dumps(vllm_cfg, indent=2) + "\n", encoding="utf-8"
    )
    ray_yaml = "\n".join(
        [
            "# Ray Serve LLM multi-LoRA deployment template (PR-075)",
            "applications:",
            "  - name: durer_multilora",
            "    route_prefix: /",
            "    import_path: ray.serve.llm:build_openai_app",
            "    args:",
            "      llm_configs:",
            "        - model_loading_config:",
            f"            model_id: {base_model}",
            f"            model_source: {base_model}",
            "          lora_config:",
            "            dynamic_lora_loading_path: ./adapter",
            "            max_num_adapters_per_replica: 8",
            "          # Expected adapter slug: " + slug,
            f"          # Receipt verified: {str(pubkey is not None).lower()}",
            "",
        ]
    )
    (serving_dir / "ray_serve_llm.yaml").write_text(ray_yaml, encoding="utf-8")
    if pubkey is not None:
        certificate = out / "evidence" / "certificate.json"
        verify_adapter_directory_receipt(
            pubkey,
            out / "adapter",
            promotion_path=out / "evidence" / "promotion.json",
            certificate_path=certificate if certificate.is_file() else None,
        )
    return {
        "out": str(out),
        "files": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
        "receipt_verified": pubkey is not None,
    }
