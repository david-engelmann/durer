import React from "react";
import type { RoutePath } from "../lib/router";

interface FooterProps {
  onNavigate: (to: RoutePath) => void;
}

export const Footer: React.FC<FooterProps> = ({ onNavigate }) => {
  const go = (e: React.MouseEvent<HTMLAnchorElement>, to: RoutePath) => {
    e.preventDefault();
    onNavigate(to);
  };

  return (
    <footer className="footer">
      <div className="container footer-inner">
        <div>
          <strong style={{ color: "var(--ink)" }}>Durer</strong> · MIT License · Named after Albrecht
          Durer · Zero external CDNs
        </div>
        <div className="footer-links">
          <a href="/sandbox" onClick={(e) => go(e, "/sandbox")}>
            Sandbox
          </a>
          <a href="/benchmarks" onClick={(e) => go(e, "/benchmarks")}>
            Benchmarks
          </a>
          <a href="/rings" onClick={(e) => go(e, "/rings")}>
            Architecture
          </a>
          <a href="/ecosystem" onClick={(e) => go(e, "/ecosystem")}>
            Ecosystem
          </a>
          <a href="https://trialproof.dev/" target="_blank" rel="noopener noreferrer">
            trialproof.dev
          </a>
          <a
            href="https://github.com/david-engelmann/durer"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
};
