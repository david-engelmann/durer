import React from "react";

interface PolyhedronMarkProps {
  size?: number;
  className?: string;
  detailed?: boolean;
}

/**
 * Geometric Durer Polyhedron (Melencolia I truncated rhombohedron) SVG mark.
 * Original vector copperplate engraving motif with zero external assets.
 */
export const PolyhedronMark: React.FC<PolyhedronMarkProps> = ({
  size = 32,
  className,
  detailed = false
}) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 120 120"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {detailed && (
        <g opacity="0.72">
          <circle cx="60" cy="60" r="56" stroke="var(--border-strong)" strokeWidth="0.9" />
          <circle
            cx="60"
            cy="60"
            r="51"
            stroke="var(--copper)"
            strokeWidth="0.8"
            strokeDasharray="2.5 3.5"
          />
          <circle cx="60" cy="60" r="44" stroke="var(--border)" strokeWidth="0.8" />
          <line x1="60" y1="2" x2="60" y2="14" stroke="var(--copper)" strokeWidth="1" />
          <line x1="60" y1="106" x2="60" y2="118" stroke="var(--copper)" strokeWidth="1" />
          <line x1="2" y1="60" x2="14" y2="60" stroke="var(--copper)" strokeWidth="1" />
          <line x1="106" y1="60" x2="118" y2="60" stroke="var(--copper)" strokeWidth="1" />
          <text
            x="60"
            y="10"
            fill="var(--ink-dim)"
            fontSize="5"
            textAnchor="middle"
            fontFamily="ui-monospace, monospace"
            letterSpacing="1.2"
          >
            RING 0
          </text>
          <text
            x="60"
            y="114"
            fill="var(--ink-dim)"
            fontSize="5"
            textAnchor="middle"
            fontFamily="ui-monospace, monospace"
            letterSpacing="1.2"
          >
            LEAN 4.36
          </text>
        </g>
      )}
      <g transform={detailed ? "translate(60 60) scale(1.12)" : "translate(60 60) scale(1.65)"}>
        {/* Outer silhouette */}
        <polygon
          points="0,-29 22,-14 25,13 0,29 -25,13 -22,-14"
          fill="var(--bg-elevated)"
          stroke="var(--copper)"
          strokeWidth={detailed ? "1.6" : "2"}
          strokeLinejoin="round"
        />
        {/* Upper crown facet */}
        <polygon
          points="0,-29 22,-14 11,-3 -11,-3 -22,-14"
          fill="var(--copper-soft)"
          stroke="var(--copper-hi)"
          strokeWidth={detailed ? "1.1" : "1.3"}
          strokeLinejoin="round"
        />
        {/* Right facet */}
        <polygon
          points="22,-14 25,13 11,19 11,-3"
          fill="var(--bg-card)"
          stroke="var(--copper)"
          strokeWidth="1"
          strokeLinejoin="round"
        />
        {/* Left engraved hatching facet */}
        <polygon
          points="-22,-14 -11,-3 -11,19 -25,13"
          fill="var(--bg-inset)"
          stroke="var(--copper)"
          strokeWidth="1"
          strokeLinejoin="round"
        />
        {/* Center pentagonal face */}
        <polygon
          points="-11,-3 11,-3 11,19 0,29 -11,19"
          fill="var(--bg-card-hover)"
          stroke="var(--copper-hi)"
          strokeWidth={detailed ? "1.1" : "1.25"}
          strokeLinejoin="round"
        />
        {/* Burin cross-hatch lines on left & right shadow planes */}
        <g stroke="var(--copper)" strokeOpacity="0.45" strokeWidth="0.7">
          <line x1="-21" y1="-8" x2="-13" y2="0" />
          <line x1="-23" y1="-2" x2="-12" y2="8" />
          <line x1="-24" y1="4" x2="-12" y2="14" />
          <line x1="-22" y1="10" x2="-14" y2="17" />
          {detailed && (
            <>
              <line x1="21" y1="-8" x2="13" y2="-1" />
              <line x1="23" y1="-1" x2="13" y2="6" />
              <line x1="24" y1="6" x2="13" y2="13" />
              <line x1="-7" y1="6" x2="7" y2="6" />
              <line x1="0" y1="2" x2="0" y2="18" />
            </>
          )}
        </g>
        {/* Center Ring-0 verdigris datum pin */}
        <circle cx="0" cy="-3" r={detailed ? "2.6" : "3"} fill="var(--verdigris)" />
      </g>
    </svg>
  );
};
