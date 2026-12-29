import { useEffect, useState } from "react";

export type RoutePath = "/" | "/simulator" | "/sandbox" | "/benchmarks" | "/rings" | "/ecosystem";

const VALID_ROUTES = new Set<string>([
  "/",
  "/simulator",
  "/sandbox",
  "/benchmarks",
  "/rings",
  "/ecosystem"
]);

export function normalizeRoute(pathname: string): RoutePath {
  const cleaned = pathname.replace(/\/+$/, "") || "/";
  if (VALID_ROUTES.has(cleaned)) {
    return cleaned as RoutePath;
  }
  return "/";
}

export function useRouter(): { path: RoutePath; navigate: (to: RoutePath) => void } {
  const [path, setPath] = useState<RoutePath>(() => normalizeRoute(window.location.pathname));

  useEffect(() => {
    const onPop = () => {
      setPath(normalizeRoute(window.location.pathname));
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navigate = (to: RoutePath) => {
    if (to === path) return;
    window.history.pushState({}, "", to);
    setPath(to);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return { path, navigate };
}
