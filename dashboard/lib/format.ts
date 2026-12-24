/**
 * Scientifically rigorous formatting helpers.
 * - Missing / NaN / infinite values render as "—" (never silently zero).
 * - p-values and q-values of 0.0 never render as literal certainty; they render as "< 1e-300".
 * - Explicit units preserved (pp vs %, nats, AA offsets).
 */

export function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

export function fmtFixed(v: number | null | undefined, digits = 3): string {
  if (!isFiniteNum(v)) return "—";
  return v.toFixed(digits);
}

export function fmtPct(v: number | null | undefined, digits = 1, alreadyPct = false): string {
  if (!isFiniteNum(v)) return "—";
  const pct = alreadyPct ? v : v * 100;
  return `${pct.toFixed(digits)}%`;
}

export function fmtSignedPct(v: number | null | undefined, digits = 2, unit = "%"): string {
  if (!isFiniteNum(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${v.toFixed(digits)}${unit}`;
}

export function fmtOddsRatio(v: number | null | undefined): string {
  if (!isFiniteNum(v)) return "—";
  if (v >= 100) return `${v.toFixed(0)}×`;
  if (v >= 10) return `${v.toFixed(1)}×`;
  return `${v.toFixed(2)}×`;
}

export function fmtPValue(v: number | null | undefined): string {
  if (!isFiniteNum(v)) return "—";
  if (v <= 0) return "< 1e-300";
  if (v < 1e-4) return v.toExponential(1);
  if (v < 0.01) return v.toFixed(4);
  return v.toFixed(3);
}

export function fmtOffset(v: number | null | undefined): string {
  if (!isFiniteNum(v)) return "—";
  const rounded = Math.abs(v - Math.round(v)) < 0.05 ? Math.round(v).toString() : v.toFixed(1);
  return v > 0 ? `+${rounded} AA` : `${rounded} AA`;
}

export function fmtConceptName(raw: string | null | undefined): string {
  if (!raw) return "Unannotated";
  return raw
    .replace(/^dom_ft_/, "Domain: ")
    .replace(/^ipr_/, "InterPro ")
    .replace(/^prosite_/, "PROSITE ")
    .replace(/^ligand_/, "Ligand: ")
    .replace(/^s1a_/, "S1A ")
    .replace(/^s8_/, "S8 ")
    .replace(/^global_ec_/, "EC: ")
    .replace(/^global_/, "")
    .replace(/^ft_/, "UniProt ")
    .replace(/_/g, " ");
}

export function fmtVerificationBadge(status: string | null | undefined): {
  label: string;
  shortLabel: string;
  tone: "emerald" | "indigo" | "cyan" | "amber" | "slate";
} {
  switch (status) {
    case "statistically_and_llm_verified":
      return { label: "Statistically + LLM Verified", shortLabel: "Stat + LLM", tone: "emerald" };
    case "llm_verified_heldout":
      return { label: "Gemini Neon Held-Out Verified", shortLabel: "LLM Verified", tone: "cyan" };
    case "statistically_verified":
      return { label: "Statistically Verified (BH q < 0.01)", shortLabel: "Stat Verified", tone: "indigo" };
    case "provisional_unverified":
      return { label: "Provisional LLM (Unverified Held-Out)", shortLabel: "Provisional", tone: "amber" };
    default:
      return { label: "Unannotated", shortLabel: "Unannotated", tone: "slate" };
  }
}

export function fmtMilestone4Tier(tier: string | null | undefined): {
  label: string;
  shortLabel: string;
  tone: "emerald" | "amber" | "slate";
} {
  switch (tier) {
    case "Tier1_prime_steering_candidate":
      return { label: "Tier 1 — Prime Steering Candidate", shortLabel: "Tier 1", tone: "emerald" };
    case "Tier2_secondary_or_circuit":
      return { label: "Tier 2 — Secondary / Circuit", shortLabel: "Tier 2", tone: "amber" };
    default:
      return { label: "Tier 3 — Observational Only", shortLabel: "Tier 3", tone: "slate" };
  }
}

export function parseCsvStrict(content: string): Record<string, string>[] {
  const rows: string[][] = [];
  let cur: string[] = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < content.length; i += 1) {
    const ch = content[i];
    if (inQuotes) {
      if (ch === '"') {
        if (content[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      cur.push(field);
      field = "";
    } else if (ch === "\n") {
      cur.push(field);
      rows.push(cur);
      cur = [];
      field = "";
    } else if (ch !== "\r") {
      field += ch;
    }
  }
  if (field.length > 0 || cur.length > 0) {
    cur.push(field);
    rows.push(cur);
  }
  if (rows.length < 2) return [];
  const headers = rows[0].map((h) => h.trim());
  return rows
    .slice(1)
    .filter((r) => r.some((cell) => cell.trim() !== ""))
    .map((r) => {
      const obj: Record<string, string> = {};
      headers.forEach((h, idx) => {
        obj[h] = r[idx] ?? "";
      });
      return obj;
    });
}

export function parseStrictNumber(raw: string | null | undefined): number | null {
  if (raw == null) return null;
  const s = raw.trim();
  if (!s) return null;
  const lower = s.toLowerCase();
  if (lower === "nan" || lower === "inf" || lower === "-inf" || lower === "infinity" || lower === "null" || lower === "none") {
    return null;
  }
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

export function parseStrictBoolean(raw: string | null | undefined): boolean | null {
  if (raw == null) return null;
  const s = raw.trim().toLowerCase();
  if (s === "true" || s === "1" || s === "yes") return true;
  if (s === "false" || s === "0" || s === "no") return false;
  return null;
}
