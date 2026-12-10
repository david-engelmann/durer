"""Phase 5 verification: symmetry equivariance, BiMuon/PES/ELO, D2L, CoDe-LoRA, SOAP, sleep."""

from __future__ import annotations

import numpy as np
import pytest

from durer.meta_learn import (
    ELOResumeBuffer,
    ELOState,
    PESParticleEstimator,
    SOAPOptimizer,
    bi_muon_neumann_hvp,
    deltanet_orthogonal_gram,
    gemma_k_eq_v_perm_invariant,
    gl_lora_invariant,
)
from durer.substrates import (
    ArrowRouter,
    CartridgeStore,
    CoDeLoRAMemory,
    EpisodicBakingError,
    EpisodicRetrievalIndex,
    PerceiverD2LHypernetwork,
    SpeculativeGovernor,
    SRWMFastWeight,
    WISEShardStore,
    eagle3_feature_fuse,
    ipo_preference_loss,
    layerskip_dropout_prob,
    layerskip_train_scale,
    prompt_pursuit_kl,
    select_best_scol_edit,
)


def test_gmt_hybrid_exact_symmetry_invariances() -> None:
    rng = np.random.default_rng(101)
    # 1. GL(r) LoRA gauge invariance: (A M, B M^{-T})
    a = rng.standard_normal((16, 4))
    b = rng.standard_normal((24, 4))
    m = rng.standard_normal((4, 4)) + np.eye(4) * 2.0
    m_inv_t = np.linalg.inv(m).T
    inv1 = gl_lora_invariant(a, b)
    inv2 = gl_lora_invariant(a @ m, b @ m_inv_t)
    assert np.allclose(inv1, inv2, atol=1e-5)

    # 2. O(d_k) GatedDeltaNet orthogonal invariance
    wq = rng.standard_normal((12, 16))
    wk = rng.standard_normal((12, 16))
    q_orth, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    g1 = deltanet_orthogonal_gram(wq, wk)
    g2 = deltanet_orthogonal_gram(wq @ q_orth, wk @ q_orth)
    for x, y in zip(g1, g2, strict=True):
        assert np.allclose(x, y, atol=1e-5)

    # 3. Gemma 4 global attention_k_eq_v S_{d_k} head-permutation invariance
    wo = rng.standard_normal((16, 20))
    gq = rng.standard_normal(16)
    gk = rng.standard_normal(16)
    perm = rng.permutation(16)
    p_mat = np.eye(16)[perm]
    f1 = gemma_k_eq_v_perm_invariant(wq, wk, wo, gq, gk)
    f2 = gemma_k_eq_v_perm_invariant(wq @ p_mat, wk @ p_mat, p_mat.T @ wo, gq @ p_mat, gk @ p_mat)
    for x, y in zip(f1, f2, strict=True):
        assert np.allclose(x, y, atol=1e-5)


def test_bimuon_pes_elo_and_soap_optimizer() -> None:
    # BiMuon implicit Neumann HVP
    h_diag = np.full((6, 6), 2.0)
    v = np.ones((6, 6))
    ihvp = bi_muon_neumann_hvp(lambda x: h_diag * x, v, alpha_n=0.25, q_steps=8, apply_ns5=False)
    assert np.allclose(ihvp, 0.5 * v, atol=0.05)

    # PES unbiased gradient on quadratic target ||phi - 1||^2
    target = np.ones(4)
    pes = PESParticleEstimator(num_particles=32, dim=4, sigma=0.05, seed=7)
    phi = np.zeros(4)
    for _ in range(25):
        g = pes.step(phi, lambda p: float(np.sum((p - target) ** 2)))
        phi = phi - 0.05 * g
    assert np.linalg.norm(phi - target) < 0.7

    buf = ELOResumeBuffer(resume_prob=1.0, seed=0)
    buf.push(ELOState(params=np.array([1.0, 2.0]), step=10, progress_score=0.9))
    resumed = buf.sample_or_reset(np.zeros(2))
    assert resumed.step == 10

    # SOAP optimizer decreases quadratic loss cleanly
    rng = np.random.default_rng(3)
    w = (rng.standard_normal((8, 8)) * 0.5).astype(np.float32)
    init_norm = float(np.linalg.norm(w))
    opt = SOAPOptimizer((8, 8), lr=0.15, precond_freq=5)
    for _ in range(50):
        w = opt.step(w, 2.0 * w)
    assert float(np.linalg.norm(w)) < 0.25 * init_norm


def test_perceiver_d2l_codelora_sleep_cartridges_and_speculative() -> None:
    rng = np.random.default_rng(5)
    # Perceiver D2L chunked rank concatenation
    hyp = PerceiverD2LHypernetwork(d_model=16, d_in=12, d_out=10, rank=4, d_latent=16, seed=0)
    gen = hyp.generate_lora(rng.standard_normal((20, 16)).astype(np.float32), chunk_size=8)
    assert gen.chunk_count == 3 and gen.effective_rank == 12
    assert gen.delta_weight().shape == (10, 12)

    # SRWM episode reset
    srwm = SRWMFastWeight(8, seed=1)
    srwm.write_association(np.ones(8), np.ones(8) * 3.0)
    assert not np.allclose(srwm.w_fast, srwm._w_init)
    srwm.reset_episode()
    assert np.allclose(srwm.w_fast, srwm._w_init)

    # CoDe-LoRA harmonic norm bound + ArrowRouter + WISEShardStore
    mem = CoDeLoRAMemory(12, 12, svd_rank=4)
    for _ in range(5):
        norm_sq = mem.merge_task(rng.standard_normal((12, 12)) * 0.5)
        assert norm_sq <= mem.max_shared_frob_sq + 1e-4

    router = ArrowRouter(
        [
            ("exp_a", np.eye(8, 2), np.eye(2, 8)),
            ("exp_b", np.ones((8, 2)), np.ones((2, 8))),
        ]
    )
    routes = router.route_token(np.eye(8)[0], top_k=2)
    assert len(routes) == 2 and sum(p for _, p in routes) == pytest.approx(1.0)

    wise = WISEShardStore(max_shards=2)
    wise.add_shard("s1", np.zeros((4, 4)))
    wise.add_shard("s2", np.ones((4, 4)))
    with pytest.raises(OverflowError):
        wise.add_shard("s3", np.ones((4, 4)))
    wise.clear_after_sleep()
    assert wise.shard_count == 0

    # Sleep SCoL + Prompt Pursuit + ADR-0005 Cartridge episodic split
    best_idx, _ = select_best_scol_edit(
        np.array([0.8, 0.9]), np.array([0.1, 0.6]), lambda_forget=1.0
    )
    assert best_idx == 0
    assert ipo_preference_loss(-1.0, -3.0, -1.5, -2.0, beta=0.1) >= 0.0
    assert prompt_pursuit_kl(np.array([2.0, 1.0]), np.array([2.0, 1.0])) == pytest.approx(0.0)

    c_store = CartridgeStore()
    art = c_store.compile_cartridge(
        "schema_1", content_kind="procedural_schema", kv_cache=np.ones((2, 4))
    )
    assert len(art.blake3_digest) == 64
    for banned in ("episodic", "biographical", "commit_hash", "timestamp"):
        with pytest.raises(EpisodicBakingError):
            c_store.compile_cartridge("bad", content_kind=banned, kv_cache=np.ones((2, 4)))

    ret = EpisodicRetrievalIndex()
    ret.put("rec1", content_kind="commit_hash", text="commit c2dc43e landed at 2026-12-10")
    assert len(ret.query("c2dc43e")) == 1

    # SpeculativeGovernor batch-32 shutoff + LayerSkip + EAGLE-3.1
    gov = SpeculativeGovernor(max_batch_concurrency=32, default_depth=3)
    assert gov.draft_depth(1) == 3
    assert gov.draft_depth(32) == 3
    assert gov.draft_depth(33) == 0

    p_drop = layerskip_dropout_prob(15, 32, p_max=0.2)
    assert 0.0 < p_drop < 0.2
    assert layerskip_train_scale(p_drop) > 1.0
    fused = eagle3_feature_fuse(np.ones((2, 4)), np.ones((2, 4)), np.ones((2, 4)), np.ones((12, 4)))
    assert fused.shape == (2, 4)
