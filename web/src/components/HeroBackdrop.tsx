import React, { useEffect, useRef } from "react";

interface HeroBackdropProps {
  paused: boolean;
}

/**
 * Subtle, low-opacity atmospheric Canvas2D wave/contour mesh rendered along
 * the hero edge. Honors prefers-reduced-motion and pauses cleanly.
 */
export const HeroBackdrop: React.FC<HeroBackdropProps> = ({ paused }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    let rafId = 0;
    let phase = 0;

    const readColors = () => {
      const cs = getComputedStyle(document.documentElement);
      const a = cs.getPropertyValue("--mesh-color-a").trim() || "52, 211, 153";
      const b = cs.getPropertyValue("--mesh-color-b").trim() || "232, 140, 79";
      return { a, b };
    };

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth || 1200;
      const h = canvas.clientHeight || 640;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const draw = () => {
      const w = canvas.clientWidth || 1200;
      const h = canvas.clientHeight || 640;
      const { a, b } = readColors();
      ctx.clearRect(0, 0, w, h);

      // Subtle vertical dot grid concentrated toward the right half
      const spacing = 42;
      for (let x = spacing * 0.5; x < w; x += spacing) {
        const edgeFade = Math.max(0, Math.min(1, (x - w * 0.25) / (w * 0.55)));
        if (edgeFade <= 0.02) continue;
        for (let y = spacing * 0.5; y < h; y += spacing) {
          const wave = Math.sin(x * 0.008 + phase * 0.9) * Math.cos(y * 0.01 - phase * 0.5);
          const alpha = (0.14 + 0.12 * wave) * edgeFade;
          ctx.fillStyle = wave > 0.2 ? `rgba(${a}, ${alpha})` : `rgba(${b}, ${alpha * 0.7})`;
          ctx.beginPath();
          ctx.arc(x, y + wave * 3.5, 1.15, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Smooth contour ribbons sweeping across the lower-right horizon
      const ribbons = 7;
      for (let r = 0; r < ribbons; r++) {
        const baseY = h * (0.28 + r * 0.105);
        const isCopper = r % 2 === 1;
        const color = isCopper ? b : a;
        ctx.strokeStyle = `rgba(${color}, ${0.22 - r * 0.018})`;
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        for (let x = 0; x <= w; x += 24) {
          const fade = Math.max(0, (x - w * 0.18) / (w * 0.82));
          const y =
            baseY +
            Math.sin(x * 0.0038 + phase + r * 0.68) * (24 + r * 5) * (0.4 + fade * 0.6) +
            Math.cos(x * 0.0072 - phase * 0.65 + r * 0.4) * 10;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    };

    resize();
    draw();

    const onResize = () => {
      resize();
      draw();
    };
    window.addEventListener("resize", onResize);

    if (!paused && !reducedMotion) {
      const tick = () => {
        phase += 0.0045;
        draw();
        rafId = window.requestAnimationFrame(tick);
      };
      rafId = window.requestAnimationFrame(tick);
    }

    return () => {
      window.removeEventListener("resize", onResize);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [paused]);

  return <canvas ref={canvasRef} className="hero-backdrop-canvas" aria-hidden="true" />;
};
