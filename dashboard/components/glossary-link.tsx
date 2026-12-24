"use client";

import Link from "next/link";
import { GLOSSARY_ENTRIES } from "@/lib/glossary-data";
import { HelpCircle } from "lucide-react";

const GLOSSARY_MAP = new Map(GLOSSARY_ENTRIES.map((g) => [g.id, g]));

export function GlossaryLink({
  termId,
  children,
  className = "",
}: {
  termId: string;
  children: React.ReactNode;
  className?: string;
}) {
  const entry = GLOSSARY_MAP.get(termId);
  if (!entry) return <span className={className}>{children}</span>;
  return (
    <span className={`group relative inline-flex items-center gap-1 ${className}`}>
      <Link
        href={`/methods#${termId}`}
        className="inline-flex items-center gap-1 border-b border-dashed border-[var(--border-strong)] hover:border-[var(--accent)] hover:text-[var(--accent)] transition-colors"
      >
        <span>{children}</span>
        <HelpCircle className="h-3 w-3 opacity-55 group-hover:opacity-100" aria-hidden="true" />
      </Link>
      <span
        role="tooltip"
        className="pointer-events-none invisible opacity-0 group-hover:visible group-hover:opacity-100 transition-opacity duration-150 absolute left-0 top-full z-40 mt-1.5 w-72 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3 text-left text-xs font-normal leading-relaxed text-[var(--text-secondary)] shadow-lg"
      >
        <span className="block font-semibold text-[var(--text-primary)] mb-1">{entry.term}</span>
        <span>{entry.intuition}</span>
      </span>
    </span>
  );
}
