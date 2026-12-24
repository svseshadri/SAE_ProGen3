"use client";

import React, { useEffect, useRef } from "react";
import * as echarts from "echarts";
import { Download } from "lucide-react";

export function EChartsBox({
  option,
  height = 340,
  title,
  subtitle,
  exportName = "chart",
  csvRows,
  footer,
}: {
  option: echarts.EChartsOption;
  height?: number;
  title?: string;
  subtitle?: string;
  exportName?: string;
  csvRows?: Record<string, unknown>[];
  footer?: React.ReactNode;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const getThemeColors = () => {
      const dark = document.documentElement.classList.contains("dark");
      return {
        dark,
        text: dark ? "#D1D5DB" : "#344054",
        muted: dark ? "#9CA3AF" : "#667085",
        grid: dark ? "#1F2937" : "#EAECF0",
        tooltipBg: dark ? "#111827" : "#FFFFFF",
        tooltipBorder: dark ? "#374151" : "#E4E7EC",
      };
    };

    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;

    const applyOption = () => {
      const c = getThemeColors();
      const base: echarts.EChartsOption = {
        backgroundColor: "transparent",
        textStyle: {
          fontFamily: "var(--font-geist-sans), system-ui, sans-serif",
          color: c.text,
        },
        tooltip: {
          backgroundColor: c.tooltipBg,
          borderColor: c.tooltipBorder,
          textStyle: { color: c.text, fontSize: 12 },
          ...(typeof option.tooltip === "object" && !Array.isArray(option.tooltip) ? option.tooltip : {}),
        },
        ...option,
      };
      chart.setOption(base, true);
    };

    applyOption();

    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);

    const mo = new MutationObserver(() => applyOption());
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    return () => {
      ro.disconnect();
      mo.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, [option]);

  const exportPng = () => {
    const chart = chartRef.current;
    if (!chart) return;
    const url = chart.getDataURL({ type: "png", pixelRatio: 3, backgroundColor: document.documentElement.classList.contains("dark") ? "#0B0F17" : "#FFFFFF" });
    const a = document.createElement("a");
    a.href = url;
    a.download = `${exportName}.png`;
    a.click();
  };

  const exportCsv = () => {
    if (!csvRows || csvRows.length === 0) return;
    const headers = Object.keys(csvRows[0]);
    const esc = (v: unknown) => {
      if (v == null) return "";
      const s = String(v);
      return s.includes(",") || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const csv = [headers.join(","), ...csvRows.map((r) => headers.map((h) => esc(r[h])).join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${exportName}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="atlas-card p-5 flex flex-col">
      {(title || subtitle) && (
        <div className="flex items-start justify-between gap-3 mb-3">
          <div>
            {title && <h3 className="text-sm font-semibold text-[var(--text-primary)]">{title}</h3>}
            {subtitle && <p className="text-xs text-[var(--text-secondary)] mt-0.5">{subtitle}</p>}
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={exportPng}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-[var(--border)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              title="Export 3x PNG"
            >
              <Download className="h-3 w-3" />
              <span>PNG</span>
            </button>
            {csvRows && csvRows.length > 0 && (
              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-[var(--border)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
                title="Download underlying CSV data"
              >
                <Download className="h-3 w-3" />
                <span>CSV</span>
              </button>
            )}
          </div>
        </div>
      )}
      <div ref={containerRef} style={{ width: "100%", height }} />
      {footer && <div className="mt-3 pt-2.5 border-t border-[var(--border)] text-[11.5px] text-[var(--text-secondary)]">{footer}</div>}
    </div>
  );
}
