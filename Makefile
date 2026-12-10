CARGO ?= cargo
PYTHON ?= python3

.PHONY: fmt lint test test-rust test-py check-linux package-check clean

fmt:
	$(CARGO) fmt --all

lint:
	$(CARGO) fmt --all -- --check
	$(CARGO) clippy --workspace --all-targets -- -D warnings
	ruff check durer tests
	ruff format --check durer tests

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
