import React, { useState } from "react";
import { PolyhedronMark } from "./PolyhedronMark";
import type { RoutePath } from "../lib/router";

interface NavbarProps {
  path: RoutePath;
  onNavigate: (to: RoutePath) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
}

const NAV_ITEMS: { to: RoutePath; label: string }[] = [
  { to: "/", label: "Overview" },
  { to: "/simulator", label: "Simulator" },
  { to: "/benchmarks", label: "Benchmarks" },
  { to: "/rings", label: "Rings" },
  { to: "/ecosystem", label: "Ecosystem" }
];

export const Navbar: React.FC<NavbarProps> = ({ path, onNavigate, theme, onToggleTheme }) => {
  const [menuOpen, setMenuOpen] = useState(false);

  const handleNav = (e: React.MouseEvent<HTMLAnchorElement>, to: RoutePath) => {
    e.preventDefault();
    onNavigate(to);
    setMenuOpen(false);
  };

  return (
    <header className="navbar">
      <div className="container nav-inner">
        <a href="/" className="brand-link" onClick={(e) => handleNav(e, "/")}>
          <PolyhedronMark size={34} />
          <span className="brand-wordmark">
            <span className="brand-name">DURER</span>
            <span className="brand-sub">v1.0.0 · Ring-0</span>
          </span>
        </a>

        <nav className="nav-links" aria-label="Primary">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.to}
              href={item.to}
              className={`nav-tab${path === item.to ? " active" : ""}`}
              aria-current={path === item.to ? "page" : undefined}
              onClick={(e) => handleNav(e, item.to)}
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="nav-actions">
          <a
            href="https://github.com/david-engelmann/durer"
            className="icon-btn"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
          </a>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light vellum" : "dark obsidian"} theme`}
            title={`Switch to ${theme === "dark" ? "Vellum Light" : "Obsidian Dark"}`}
          >
            {theme === "dark" ? "Vellum" : "Obsidian"}
          </button>
          <button
            type="button"
            className="icon-btn mobile-menu-btn"
            onClick={() => setMenuOpen((v) => !v)}
            aria-expanded={menuOpen}
            aria-label="Toggle navigation menu"
          >
            {menuOpen ? "Close" : "Menu"}
          </button>
        </div>
      </div>

      <div className={`mobile-drawer${menuOpen ? " open" : ""}`} aria-label="Mobile navigation">
        {NAV_ITEMS.map((item) => (
          <a
            key={item.to}
            href={item.to}
            className={`nav-tab${path === item.to ? " active" : ""}`}
            aria-current={path === item.to ? "page" : undefined}
            onClick={(e) => handleNav(e, item.to)}
          >
            {item.label}
          </a>
        ))}
      </div>
    </header>
  );
};
