"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Activity,
  BookOpen,
  Bookmark,
  ChevronLeft,
  ChevronRight,
  Clock,
  Dna,
  GitCompare,
  Grid3X3,
  Home,
  Menu,
  Moon,
  Search,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import { useBookmarks, useRecentFeatures, useThemeMode } from "@/lib/client-store";
import { fmtConceptName } from "@/lib/format";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: Home },
  { href: "/atlas", label: "Feature Atlas", icon: Grid3X3 },
  { href: "/proteins", label: "Protein Explorer", icon: Dna },
  { href: "/compare", label: "Feature Compare", icon: GitCompare },
  { href: "/fidelity", label: "Model Fidelity", icon: Activity },
  { href: "/validation", label: "Bio Validation", icon: ShieldCheck },
  { href: "/methods", label: "Methods & Glossary", icon: BookOpen },
];

type SearchPayload = {
  features: Array<{ id: number; llm: string | null; concept: string | null; vstatus: string; f1: number | null }>;
  proteins: Array<{ accession: string; organism: string | null; role: string; n_active_latents: number }>;
  glossary: Array<{ id: string; term: string; category: string }>;
};

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { dark, toggle } = useThemeMode();
  const { bookmarks } = useBookmarks();
  const { recent } = useRecentFeatures();

  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchPayload | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((v) => !v);
      } else if (e.key === "Escape") {
        setCmdOpen(false);
        setDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!cmdOpen) return;
    let alive = true;
    const t = setTimeout(async () => {
      try {
        const res = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
        if (res.ok && alive) {
          setResults((await res.json()) as SearchPayload);
        }
      } catch {
        // ignore network hiccup
      }
    }, 100);
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [cmdOpen, query]);

  const segments = pathname.split("/").filter(Boolean);

  return (
    <div className="min-h-screen flex bg-[var(--bg)] text-[var(--text-primary)]">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:flex flex-col shrink-0 border-r border-[var(--border)] bg-[var(--surface)] transition-[width] duration-200 sticky top-0 h-screen ${
          collapsed ? "w-[68px]" : "w-[244px]"
        }`}
      >
        <div className="h-14 flex items-center justify-between px-3.5 border-b border-[var(--border)]">
          <Link href="/" className="flex items-center gap-2.5 overflow-hidden">
            <div className="h-7 w-7 rounded-lg bg-[var(--accent)] text-white flex items-center justify-center font-mono text-xs font-bold shrink-0">
              P3
            </div>
            {!collapsed && (
              <div className="truncate">
                <div className="text-sm font-semibold tracking-tight leading-none">ProGen-3 Atlas</div>
                <div className="text-[10px] text-[var(--text-secondary)] mt-0.5 font-mono">Romero Lab · L6 32K</div>
              </div>
            )}
          </Link>
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="p-1.5 rounded-lg text-[var(--text-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--text-primary)]"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        <nav className="flex-1 p-2.5 space-y-1 overflow-y-auto" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                title={collapsed ? label : undefined}
                className={`flex items-center gap-2.5 px-2.5 py-2 rounded-xl text-[13px] font-medium transition-colors ${
                  active
                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "text-[var(--text-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!collapsed && <span className="truncate">{label}</span>}
              </Link>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="p-3 m-2.5 rounded-xl bg-[var(--surface-subtle)] border border-[var(--border)] text-[11px] space-y-1">
            <div className="font-semibold text-[var(--text-primary)] flex items-center justify-between">
              <span>Reference Model</span>
              <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--accent)]">
                Seed 137
              </span>
            </div>
            <div className="font-mono text-[10.5px] text-[var(--text-secondary)]">m2a_s1a10_fullseq_auxk</div>
            <div className="text-[10.5px] text-[var(--text-secondary)]">ProGen-3 112M · L6 · TopK 32</div>
            <div className="pt-1 flex items-center gap-1.5 text-[10px]">
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--success)]" />
              <span className="text-[var(--text-secondary)]">Gate W PASS · Gate F PARTIAL</span>
            </div>
          </div>
        )}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-black/40" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 w-64 bg-[var(--surface)] border-r border-[var(--border)] p-4 flex flex-col">
            <div className="flex items-center justify-between pb-3 border-b border-[var(--border)]">
              <span className="font-semibold text-sm">ProGen-3 Feature Atlas</span>
              <button type="button" onClick={() => setMobileOpen(false)} aria-label="Close navigation">
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="mt-3 space-y-1">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
                return (
                  <Link
                    key={href}
                    href={href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm font-medium ${
                      active ? "bg-[var(--accent-soft)] text-[var(--accent)]" : "text-[var(--text-secondary)]"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{label}</span>
                  </Link>
                );
              })}
            </nav>
          </div>
        </div>
      )}

      {/* Main Content Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 h-14 border-b border-[var(--border)] bg-[var(--surface)]/92 backdrop-blur px-4 md:px-6 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-1.5 rounded-lg text-[var(--text-secondary)] hover:bg-[var(--surface-subtle)]"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>

            {/* Breadcrumbs */}
            <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] truncate">
              <Link href="/" className="hover:text-[var(--text-primary)] font-medium">
                Atlas
              </Link>
              {segments.map((seg, i) => {
                const href = "/" + segments.slice(0, i + 1).join("/");
                const isLast = i === segments.length - 1;
                return (
                  <React.Fragment key={href}>
                    <span className="opacity-40">/</span>
                    {isLast ? (
                      <span className="font-mono text-[var(--text-primary)] font-medium truncate">{seg}</span>
                    ) : (
                      <Link href={href} className="hover:text-[var(--text-primary)] capitalize">
                        {seg}
                      </Link>
                    )}
                  </React.Fragment>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2">
            {/* Global Search / Cmd+K trigger */}
            <button
              type="button"
              onClick={() => setCmdOpen(true)}
              className="flex items-center gap-2 px-3 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] text-xs text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] transition-colors"
            >
              <Search className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Search features, proteins, terms…</span>
              <kbd className="hidden md:inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono rounded border border-[var(--border)] bg-[var(--surface)]">
                ⌘K
              </kbd>
            </button>

            {/* Bookmarks & Recently Viewed */}
            <button
              type="button"
              onClick={() => setDrawerOpen((v) => !v)}
              className="relative p-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              aria-label="Bookmarks and recently viewed features"
              title="Bookmarks & Recent"
            >
              <Bookmark className="h-4 w-4" />
              {bookmarks.length > 0 && (
                <span className="absolute -top-1 -right-1 h-4 min-w-[16px] px-1 rounded-full bg-[var(--accent)] text-white text-[9px] font-mono flex items-center justify-center">
                  {bookmarks.length}
                </span>
              )}
            </button>

            {/* Light / Dark Mode Toggle */}
            <button
              type="button"
              onClick={toggle}
              className="p-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
              title={dark ? "Light mode" : "Dark mode"}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Bookmarks & Recent Popover */}
        {drawerOpen && (
          <div className="fixed right-4 top-16 z-40 w-80 atlas-card p-4 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                Saved & Recent
              </span>
              <button type="button" onClick={() => setDrawerOpen(false)} aria-label="Close bookmarks">
                <X className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
              </button>
            </div>
            <div>
              <div className="text-xs font-medium flex items-center gap-1.5 mb-2">
                <Bookmark className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>Bookmarked Features ({bookmarks.length})</span>
              </div>
              {bookmarks.length === 0 ? (
                <p className="text-xs text-[var(--text-secondary)]">Bookmark features from any Feature page or Atlas row.</p>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {bookmarks.map((id) => (
                    <Link
                      key={id}
                      href={`/features/${id}`}
                      onClick={() => setDrawerOpen(false)}
                      className="px-2 py-1 rounded-lg bg-[var(--accent-soft)] text-[var(--accent)] font-mono text-xs hover:opacity-80"
                    >
                      z[{id}]
                    </Link>
                  ))}
                </div>
              )}
            </div>
            <div className="border-t border-[var(--border)] pt-3">
              <div className="text-xs font-medium flex items-center gap-1.5 mb-2">
                <Clock className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
                <span>Recently Viewed</span>
              </div>
              {recent.length === 0 ? (
                <p className="text-xs text-[var(--text-secondary)]">No features viewed yet in this session.</p>
              ) : (
                <div className="space-y-1 max-h-44 overflow-y-auto">
                  {recent.map((item) => (
                    <Link
                      key={item.id}
                      href={`/features/${item.id}`}
                      onClick={() => setDrawerOpen(false)}
                      className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-xs"
                    >
                      <span className="font-mono text-[var(--accent)] shrink-0">z[{item.id}]</span>
                      <span className="truncate text-[var(--text-secondary)]">{item.label}</span>
                    </Link>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Command Palette Modal (Ctrl/Cmd + K) */}
        {cmdOpen && (
          <div className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4">
            <div className="fixed inset-0 bg-black/45 backdrop-blur-[2px]" onClick={() => setCmdOpen(false)} />
            <div className="relative z-10 w-full max-w-xl atlas-card overflow-hidden">
              <div className="flex items-center gap-2.5 px-4 py-3 border-b border-[var(--border)]">
                <Search className="h-4 w-4 text-[var(--text-secondary)]" />
                <input
                  autoFocus
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Jump to latent ID (e.g. 14459), concept (His57, GPCR), protein (Q5U405), or page…"
                  className="flex-1 bg-transparent text-sm outline-none text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)]"
                />
                <button
                  type="button"
                  onClick={() => setCmdOpen(false)}
                  className="text-[11px] font-mono px-1.5 py-0.5 rounded border border-[var(--border)] text-[var(--text-secondary)]"
                >
                  ESC
                </button>
              </div>

              <div className="max-h-[60vh] overflow-y-auto p-3 space-y-4">
                <div>
                  <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)] px-2 mb-1.5">
                    Features (Seed 137 · 32,768 Latents)
                  </div>
                  <div className="space-y-0.5">
                    {(results?.features ?? []).map((f) => (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => {
                          setCmdOpen(false);
                          router.push(`/features/${f.id}`);
                        }}
                        className="w-full text-left flex items-center justify-between gap-3 px-2.5 py-2 rounded-lg hover:bg-[var(--surface-subtle)] text-xs"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="font-mono font-semibold text-[var(--accent)] shrink-0">z[{f.id}]</span>
                          <span className="truncate text-[var(--text-primary)]">
                            {f.llm || fmtConceptName(f.concept)}
                          </span>
                        </div>
                        <span className="font-mono text-[11px] text-[var(--text-secondary)] shrink-0">
                          {f.f1 != null ? `F1 ${f.f1.toFixed(2)}` : f.vstatus}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>

                {(results?.proteins?.length ?? 0) > 0 && (
                  <div>
                    <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)] px-2 mb-1.5">
                      Evaluated Proteins (Non-Reserved)
                    </div>
                    <div className="space-y-0.5">
                      {results!.proteins.map((p) => (
                        <button
                          key={p.accession}
                          type="button"
                          onClick={() => {
                            setCmdOpen(false);
                            router.push(`/proteins/${p.accession}`);
                          }}
                          className="w-full text-left flex items-center justify-between gap-3 px-2.5 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-xs"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="font-mono font-semibold text-[var(--accent-2)]">{p.accession}</span>
                            <span className="truncate text-[var(--text-secondary)]">{p.organism || p.role.toUpperCase()}</span>
                          </div>
                          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                            {p.n_active_latents} latents
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {(results?.glossary?.length ?? 0) > 0 && (
                  <div>
                    <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)] px-2 mb-1.5">
                      Methods & Glossary
                    </div>
                    <div className="space-y-0.5">
                      {results!.glossary.map((g) => (
                        <button
                          key={g.id}
                          type="button"
                          onClick={() => {
                            setCmdOpen(false);
                            router.push(`/methods#${g.id}`);
                          }}
                          className="w-full text-left flex items-center justify-between px-2.5 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-xs"
                        >
                          <span>{g.term}</span>
                          <span className="text-[10.5px] text-[var(--text-secondary)]">{g.category}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 md:px-8 py-6 md:py-8">
          {children}
        </main>

        <footer className="border-t border-[var(--border)] bg-[var(--surface)] px-4 md:px-8 py-4 text-xs text-[var(--text-secondary)]">
          <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="font-medium text-[var(--text-primary)]">ProGen-3 Feature Atlas</span> · Romero Lab · Local Read-Only Research Companion (`m2a_s1a10_fullseq_auxk` Seed 137)
            </div>
            <div className="flex items-center gap-4">
              <Link href="/methods" className="hover:text-[var(--accent)]">Methods & Glossary</Link>
              <Link href="/methods#provenance" className="hover:text-[var(--accent)]">Data Provenance</Link>
              <span className="font-mono">Gate W: PASS · Gate Q: BLOCKED · Gate F: NOT RUN</span>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
