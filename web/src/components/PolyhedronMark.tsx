import React from "react";

interface PolyhedronMarkProps {
  size?: number;
  className?: string;
}

/**
 * Clean geometric Durer truncated rhombohedron mark.
 * Self-contained vector SVG, zero external assets.
 */
export const PolyhedronMark: React.FC<PolyhedronMarkProps> = ({ size = 26, className }) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <g transform="translate(32 32)">
        <polygon
          points="0,-26 21,-13 24,12 0,26 -24,12 -21,-13"
          fill="var(--bg-card)"
          stroke="var(--emerald)"
          strokeWidth="2.2"
          strokeLinejoin="round"
        />
        <polygon
          points="0,-26 21,-13 10,-3 -10,-3 -21,-13"
          fill="var(--emerald-soft)"
          stroke="var(--emerald-hi)"
          strokeWidth="1.4"
          strokeLinejoin="round"
        />
        <polygon
          points="-21,-13 -10,-3 -10,16 -24,12"
          fill="var(--bg-inset)"
          stroke="var(--border-strong)"
          strokeWidth="1.2"
          strokeLinejoin="round"
        />
        <polygon
          points="21,-13 24,12 10,16 10,-3"
          fill="var(--copper-soft)"
          stroke="var(--copper)"
          strokeWidth="1.2"
          strokeLinejoin="round"
        />
        <polygon
          points="-10,-3 10,-3 10,16 0,26 -10,16"
          fill="var(--bg-elevated)"
          stroke="var(--emerald)"
          strokeWidth="1.35"
          strokeLinejoin="round"
        />
        <circle cx="0" cy="-3" r="3" fill="var(--copper)" />
      </g>
    </svg>
  );
};
