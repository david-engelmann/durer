import React from "react";
import { ECOSYSTEM_REPOS } from "../data/durerData";

export const EcosystemView: React.FC = () => {
  return (
    <div className="container">
      <div className="page-intro">
        <div className="section-eyebrow">Modular Stack · Frozen v1.0 Contracts</div>
        <h1 className="page-title">Five-Repository Open-Weight RSI Ecosystem</h1>
        <p className="page-lead">
          Every repository works standalone and interoperates through frozen cryptographic schemas
          tested in <code>tests/test_sister_repo_interop.py</code>. Zero lock-in to any IDE
          assistant or proprietary runtime.
        </p>
      </div>

      <div className="eco-grid">
        {ECOSYSTEM_REPOS.map((repo) => (
          <div key={repo.name} className={`surface eco-card${repo.highlight ? " highlight" : ""}`}>
            <div>
              <div className="eco-card-top">
                <h2 className="eco-title">{repo.name}</h2>
                <span className={`badge ${repo.highlight ? "badge-pass" : "badge-steel"}`}>
                  {repo.version}
                </span>
              </div>
              <p style={{ margin: "10px 0 0", fontSize: 13.5, color: "var(--ink-muted)", lineHeight: 1.55 }}>
                {repo.role}
              </p>
            </div>

            <div>
              <div className="kv-key" style={{ marginBottom: 6 }}>
                Frozen Wire Contract
              </div>
              <div className="eco-wire">{repo.wireContract}</div>
              <div style={{ display: "flex", gap: 8, marginTop: 14, flexWrap: "wrap" }}>
                <a
                  href={repo.url}
                  className={repo.highlight ? "btn btn-sm btn-primary" : "btn btn-sm"}
                  target={repo.url.startsWith("https://durer.online") ? undefined : "_blank"}
                  rel={repo.url.startsWith("https://durer.online") ? undefined : "noopener noreferrer"}
                >
                  Open site
                </a>
                <a
                  href={repo.repoUrl}
                  className="btn btn-sm"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  GitHub ↗
                </a>
              </div>
            </div>
          </div>
        ))}
      </div>

      <section className="section">
        <div className="surface-elevated">
          <div className="section-eyebrow" style={{ marginBottom: 10 }}>
            End-to-End Verification Chain
          </div>
          <p style={{ margin: 0, fontSize: 15, color: "var(--ink-secondary)", maxWidth: "78ch", lineHeight: 1.68 }}>
            <code>hardground</code> seals vacuity-filtered evaluation slices (
            <code>eval_cone_blake3</code>) &rarr; <code>durer</code> runs gated RL inside Rings 0–3
            and signs <code>.receipt.sig</code> &rarr; <code>schlieren</code> issues the{" "}
            <code>MechEval</code> witness over factorized LoRA diffs &rarr; <code>drypoint</code>{" "}
            independently attests <code>SafeMeasuredTVCommit</code> across paranoid Lean kernels
            &rarr; <code>trialproof</code> publishes reproducible zero-contamination rankings at{" "}
            <a href="https://trialproof.dev/" target="_blank" rel="noopener noreferrer">
              trialproof.dev
            </a>
            .
          </p>
        </div>
      </section>
    </div>
  );
};
