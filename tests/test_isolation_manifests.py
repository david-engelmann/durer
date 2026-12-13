"""Audit Docker Compose, OCI seccomp, and Kubernetes manifests for 4-ring isolation invariants."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_DIR = REPO_ROOT / "deploy" / "docker"
K8S_DIR = REPO_ROOT / "deploy" / "k8s"


# TST-009: Docker Compose & Seccomp manifest hardening
def test_docker_compose_four_ring_hardening() -> None:
    compose = yaml.safe_load((DOCKER_DIR / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["networks"]["sync-net"]["internal"] is True

    services = compose["services"]
    expected = {"ring0-commitd", "ring1-verifier", "ring2-vllm", "ring3-harness", "edge-adapters"}
    assert set(services.keys()) == expected

    uids = set()
    for name, svc in services.items():
        assert svc.get("privileged") is not True, f"{name} must never be privileged"
        assert svc["read_only"] is True, f"{name} must use read_only rootfs"
        assert "ALL" in svc["cap_drop"], f"{name} must drop ALL capabilities"
        assert "no-new-privileges:true" in svc["security_opt"]
        uid = svc["user"].split(":")[0]
        assert uid != "0", f"{name} must not run as root"
        uids.add(uid)

    assert len(uids) == len(expected), "Each ring service must run under a distinct UID"
    assert services["ring1-verifier"]["network_mode"] == "none"
    assert services["ring3-harness"]["network_mode"] == "none"
    assert any("seccomp=" in opt for opt in services["ring3-harness"]["security_opt"])
    assert services["edge-adapters"]["ports"] == ["127.0.0.1:8080:8080"]


def test_docker_ring3_seccomp_blocks_af_unix_and_kernel_surfaces() -> None:
    profile = json.loads((DOCKER_DIR / "seccomp-ring3.json").read_text(encoding="utf-8"))
    assert profile["defaultAction"] == "SCMP_ACT_ERRNO"

    blocked_names: set[str] = set()
    for rule in profile["syscalls"]:
        if rule["action"] == "SCMP_ACT_ERRNO":
            blocked_names.update(rule["names"])

    for critical in (
        "socket",
        "socketpair",
        "connect",
        "bind",
        "ptrace",
        "bpf",
        "io_uring_setup",
        "mount",
        "unshare",
    ):
        assert critical in blocked_names, f"{critical} must be blocked in seccomp-ring3.json"


# TST-010: Kubernetes restricted PSS, default-deny NetworkPolicy, and Kata Firecracker
def test_k8s_restricted_pss_network_policies_and_kata_fc() -> None:
    ns_docs = list(yaml.safe_load_all((K8S_DIR / "namespaces.yaml").read_text(encoding="utf-8")))
    assert len(ns_docs) == 5
    for ns in ns_docs:
        labels = ns["metadata"]["labels"]
        assert labels["pod-security.kubernetes.io/enforce"] == "restricted"

    netpol_docs = list(
        yaml.safe_load_all((K8S_DIR / "network-policies.yaml").read_text(encoding="utf-8"))
    )
    deny_namespaces = {
        doc["metadata"]["namespace"]
        for doc in netpol_docs
        if doc["metadata"]["name"] == "default-deny-all"
    }
    assert deny_namespaces == {
        "durer-ring0",
        "durer-ring1",
        "durer-ring2",
        "durer-ring3",
        "durer-edge",
    }
    # Ring 1 and Ring 3 must have ZERO egress allow policies.
    egress_allow_ns = {
        doc["metadata"]["namespace"]
        for doc in netpol_docs
        if "Egress" in doc["spec"].get("policyTypes", [])
        and doc["metadata"]["name"] != "default-deny-all"
    }
    assert "durer-ring1" not in egress_allow_ns
    assert "durer-ring3" not in egress_allow_ns

    workloads = list(yaml.safe_load_all((K8S_DIR / "workloads.yaml").read_text(encoding="utf-8")))
    by_name = {w["metadata"]["name"]: w for w in workloads}
    assert by_name["ring3-harness"]["spec"]["template"]["spec"]["runtimeClassName"] == "kata-fc"

    uids = set()
    for _name, doc in by_name.items():
        pod_spec = doc["spec"]["template"]["spec"]
        assert pod_spec["automountServiceAccountToken"] is False
        pod_sc = pod_spec["securityContext"]
        assert pod_sc["runAsNonRoot"] is True
        assert pod_sc["seccompProfile"]["type"] == "RuntimeDefault"
        uids.add(pod_sc["runAsUser"])
        for c in pod_spec["containers"]:
            csc = c["securityContext"]
            assert csc["allowPrivilegeEscalation"] is False
            assert csc["readOnlyRootFilesystem"] is True
            assert "ALL" in csc["capabilities"]["drop"]

    assert len(uids) == 5
