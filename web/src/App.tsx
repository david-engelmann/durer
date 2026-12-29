import React, { useEffect, useState } from "react";
import { Footer } from "./components/Footer";
import { Navbar } from "./components/Navbar";
import { useRouter } from "./lib/router";
import { BenchmarksView } from "./views/BenchmarksView";
import { EcosystemView } from "./views/EcosystemView";
import { OverviewView } from "./views/OverviewView";
import { RingsView } from "./views/RingsView";
import { SimulatorView } from "./views/SimulatorView";

function readInitialTheme(): "dark" | "light" {
  try {
    const stored = window.localStorage.getItem("durer-theme");
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // ignore storage errors
  }
  return "dark";
}

export const App: React.FC = () => {
  const { path, navigate } = useRouter();
  const [theme, setTheme] = useState<"dark" | "light">(readInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("durer-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === "dark" ? "light" : "dark"));

  let view: React.ReactNode;
  switch (path) {
    case "/simulator":
    case "/sandbox":
      view = <SimulatorView />;
      break;
    case "/benchmarks":
      view = <BenchmarksView />;
      break;
    case "/rings":
      view = <RingsView />;
      break;
    case "/ecosystem":
      view = <EcosystemView />;
      break;
    default:
      view = <OverviewView onNavigate={navigate} />;
      break;
  }

  return (
    <>
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>
      <Navbar path={path} onNavigate={navigate} theme={theme} onToggleTheme={toggleTheme} />
      <main id="main-content" className="page-main">
        {view}
      </main>
      <Footer onNavigate={navigate} />
    </>
  );
};
