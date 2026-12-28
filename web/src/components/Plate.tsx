import React from "react";

interface PlateProps {
  children: React.ReactNode;
  className?: string;
  framed?: boolean;
}

export const Plate: React.FC<PlateProps> = ({ children, className = "", framed = false }) => {
  return (
    <div className={`plate${framed ? " plate-framed" : ""}${className ? ` ${className}` : ""}`}>
      {children}
    </div>
  );
};
