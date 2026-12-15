CARGO ?= cargo
PYTHON ?= python3

.PHONY: fmt lint test test-rust test-py check-linux package-check clean

fmt:
	$(CARGO) fmt --all
	$(CARGO) fmt --manifest-path daemon/durer-py/Cargo.toml

lint:
	$(CARGO) fmt --all -- --check
	$(CARGO) fmt --manifest-path daemon/durer-py/Cargo.toml -- --check
	$(CARGO) clippy --workspace --all-targets --locked -- -D warnings
	$(CARGO) clippy --manifest-path daemon/durer-py/Cargo.toml --locked -- -D warnings
	ruff check durer tests scripts
	ruff format --check durer tests scripts/ci

test-rust:
	$(CARGO) test --workspace

test-py:
	$(PYTHON) -m pytest -v

test: test-rust test-py

check-linux:
	$(CARGO) check --workspace --target x86_64-unknown-linux-gnu

package-check:
	$(CARGO) package -p durer --allow-dirty --no-verify
	$(CARGO) package -p durer-sandbox --allow-dirty --no-verify
	$(PYTHON) -m build --no-isolation --outdir dist

clean:
	rm -rf target dist build *.egg-info .pytest_cache

# Dev/training env checks (see docs/fleet/DEVENV_REPORT.md)
VENV_PY ?= .venv/bin/python

.PHONY: devenv-check train-baseline train-grpo train-test launch-check
devenv-check:
	$(VENV_PY) scripts/devenv/check_gsm8k.py
	$(VENV_PY) scripts/devenv/check_lmstudio.py
	$(VENV_PY) scripts/devenv/smoke_torch_train.py

train-test:
	$(VENV_PY) -m pytest tests/test_train_pure.py tests/test_train_torch.py -q

train-baseline:
	$(VENV_PY) -m durer.train.eval_gsm8k --model Qwen/Qwen3-0.6B --out runs/eval/qwen3-0.6b-base
	$(VENV_PY) -m durer.train.eval_gsm8k --model Qwen/Qwen3-1.7B --out runs/eval/qwen3-1.7b-base

train-grpo:
	$(VENV_PY) -m durer.train.grpo --model Qwen/Qwen3-0.6B --adapter-type tinylora --u 13 --rank 8 --steps 100 --out runs/grpo/qwen3-0.6b-tinylora

launch-check:
	$(CARGO) fmt --all -- --check
	$(CARGO) fmt --manifest-path daemon/durer-py/Cargo.toml -- --check
	$(CARGO) clippy --workspace --all-targets --locked -- -D warnings
	$(CARGO) clippy --manifest-path daemon/durer-py/Cargo.toml --locked -- -D warnings
	$(CARGO) test --workspace --locked
	$(CARGO) deny check advisories bans licenses sources
	$(CARGO) deny --manifest-path daemon/durer-py/Cargo.toml check advisories bans licenses sources
	.venv/bin/ruff check durer tests scripts
	.venv/bin/ruff format --check durer tests scripts/ci
	$(VENV_PY) -m pytest -q -rs
	$(VENV_PY) -m durer.train.power --p0 0.60 --n 500
	$(VENV_PY) -m durer.cli loop --config configs/loop_smoke.yaml --dry-run
