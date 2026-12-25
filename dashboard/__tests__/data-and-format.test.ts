import { describe, expect, it } from "vitest";
import fs from "fs";
import path from "path";
import {
  fmtConceptName,
  fmtOffset,
  fmtPValue,
  fmtPct,
  parseCsvStrict,
  parseStrictBoolean,
  parseStrictNumber,
} from "../lib/format";
import {
  AtlasFeatureCompactSchema,
  DataSourceManifestSchema,
  ProteinDetailSchema,
  ProteinIndexRowSchema,
} from "../lib/schemas";
import {
  filterAndSortFeatures,
  getFeatureById,
  getAtlasCompact,
  getProteinByAccession,
  getProteinsIndex,
} from "../lib/data-loader";
import { GLOSSARY_ENTRIES } from "../lib/glossary-data";

describe("Scientific formatting and strict CSV parsing", () => {
  it("never displays p=0 or q=0 as literal certainty", () => {
    expect(fmtPValue(0)).toBe("< 1e-300");
    expect(fmtPValue(1e-106)).toBe("1.0e-106");
    expect(fmtPValue(0.0042)).toBe("0.0042");
    expect(fmtPValue(null)).toBe("—");
    expect(fmtPValue(Number.NaN)).toBe("—");
  });

  it("preserves missing values as null rather than zero", () => {
    expect(parseStrictNumber("")).toBeNull();
    expect(parseStrictNumber("NaN")).toBeNull();
    expect(parseStrictNumber("inf")).toBeNull();
    expect(parseStrictNumber("-inf")).toBeNull();
    expect(parseStrictNumber("1.39e-72")).toBeCloseTo(1.39e-72);
    expect(parseStrictBoolean("True")).toBe(true);
    expect(parseStrictBoolean("False")).toBe(false);
    expect(parseStrictBoolean("")).toBeNull();
    expect(fmtPct(null)).toBe("—");
    expect(fmtOffset(-140)).toBe("-140 AA");
    expect(fmtOffset(14)).toBe("+14 AA");
  });

  it("parses quoted CSV fields with embedded commas and escaped quotes", () => {
    const csv = [
      'id,label,val,flag',
      '14459,"S1A catalytic serine, nucleophile ""GDSGGP""",0.923,True',
      '23839,"His57 (VLTAAHC)",NaN,False',
    ].join("\n");
    const rows = parseCsvStrict(csv);
    expect(rows).toHaveLength(2);
    expect(rows[0].label).toBe('S1A catalytic serine, nucleophile "GDSGGP"');
    expect(parseStrictNumber(rows[1].val)).toBeNull();
    expect(parseStrictBoolean(rows[0].flag)).toBe(true);
  });

  it("formats concept names readably", () => {
    expect(fmtConceptName("s1a_catalytic_ser195")).toBe("S1A catalytic ser195");
    expect(fmtConceptName("dom_ft_ig_like")).toBe("Domain: ig like");
    expect(fmtConceptName(null)).toBe("Unannotated");
  });
});

describe("Prepared dashboard data artifacts and Zod schemas", () => {
  const genDir = path.resolve(process.cwd(), ".generated");

  it("validates data_source_manifest.json and confirms reserved cohort untouched", () => {
    const man = JSON.parse(fs.readFileSync(path.join(genDir, "data_source_manifest.json"), "utf-8"));
    const parsed = DataSourceManifestSchema.parse(man);
    expect(parsed.reserved_cohort_opened).toBe(false);
    expect(parsed.n_sources).toBeGreaterThanOrEqual(15);
  });

  it("validates 32,768 atlas features and canonical Tier-1 anchors", () => {
    const atlas = getAtlasCompact();
    expect(atlas).toHaveLength(32768);
    // Spot-validate schema across key anchors + random indices
    for (const idx of [0, 4021, 6413, 14459, 23728, 23839, 24707, 32767]) {
      AtlasFeatureCompactSchema.parse(atlas[idx]);
    }
    const ser195 = getFeatureById(14459);
    expect(ser195).not.toBeNull();
    expect(ser195?.summary.off_ser).toBe(0);
    expect(ser195?.summary.llm).toContain("serine");
    expect(ser195?.partners.partner_s42).toBe(10234);
    expect(ser195?.partners.partner_s256).toBe(25253);
    expect(ser195?.exemplars?.discovery.positives.length).toBeGreaterThan(0);

    // Out-of-range feature returns null cleanly
    expect(getFeatureById(-1)).toBeNull();
    expect(getFeatureById(99999)).toBeNull();
  });

  it("verifies quick presets and reconciled counts", () => {
    const atlas = getAtlasCompact();
    const curated16 = filterAndSortFeatures(atlas, { preset: "curated_16_causal" });
    expect(curated16.length).toBe(16);
    const geminiVerified = filterAndSortFeatures(atlas, { preset: "gemini_verified" });
    expect(geminiVerified.length).toBe(264);
    const tier1 = filterAndSortFeatures(atlas, { preset: "milestone4_tier1" });
    expect(tier1.length).toBe(447);
    const universal = filterAndSortFeatures(atlas, { preset: "cross_seed_universal" });
    expect(universal.length).toBe(18293);
  });

  it("verifies Pre-Milestone 4 Task 1 circuit merge and Gate F causal evidence on z[17315] & z[22583]", () => {
    const z17315 = getFeatureById(17315);
    expect(z17315).not.toBeNull();
    expect(z17315?.summary.llm).toContain("NMFC");
    expect(z17315?.summary.llm_r).toBeCloseTo(0.4364, 3);
    expect(z17315?.summary.llm_auc).toBeCloseTo(0.8333, 3);
    expect(z17315?.summary.vstatus).toBe("statistically_and_llm_verified");
    expect(z17315?.summary.cpanel).toBe(true);
    expect(z17315?.exemplars?.discovery.positives.length).toBeGreaterThan(0);
    expect(z17315?.exemplars?.heldout_m3b.positives.length).toBeGreaterThan(0);
    expect(z17315?.causal?.in_curated_16_panel).toBe(true);
    expect(z17315?.causal?.gate_f_ar_frontier?.verdict).toBe("FAIL_S1_REPROGRAMMING");

    const z22583 = getFeatureById(22583);
    expect(z22583).not.toBeNull();
    expect(z22583?.causal?.in_curated_16_panel).toBe(true);
    expect(z22583?.causal?.gate_f_teacher_forced_knockout?.beats_both_controls_ci95).toBe(true);
    expect(z22583?.causal?.gate_f_ar_frontier?.verdict).toBe("PASS_BIPOLAR_SUPPRESSION");
  });

  it("validates protein index, detail schema, and missing-accession handling", () => {
    const prots = getProteinsIndex();
    expect(prots.length).toBeGreaterThan(2000);
    ProteinIndexRowSchema.parse(prots[0]);

    const hero = getProteinByAccession("Q5U405");
    expect(hero).not.toBeNull();
    if (hero) {
      const parsed = ProteinDetailSchema.parse(hero);
      expect(parsed.role).toBe("s1a");
      expect(parsed.activations.length).toBeGreaterThanOrEqual(3);
    }
    expect(getProteinByAccession("NONEXISTENT_ACCESSION_XYZ")).toBeNull();
  });

  it("verifies cross-seed partner consistency and invalid-ID guards", () => {
    for (const id of [14459, 23839, 4021, 23728]) {
      const feat = getFeatureById(id);
      expect(feat).not.toBeNull();
      expect(feat?.summary.univ).toBe(true);
      expect(feat?.partners.partner_s42).not.toBeNull();
      expect(feat?.partners.partner_s256).not.toBeNull();
      expect(feat?.partners.max_cos_s42 ?? 0).toBeGreaterThanOrEqual(0.65);
      expect(feat?.partners.max_cos_s256 ?? 0).toBeGreaterThanOrEqual(0.65);
    }
    expect(getFeatureById(Number.NaN)).toBeNull();
    expect(getFeatureById(14459.5)).toBeNull();
  });

  it("verifies 3-level scientific glossary completeness", () => {
    expect(GLOSSARY_ENTRIES.length).toBeGreaterThanOrEqual(30);
    const ids = new Set<string>();
    for (const entry of GLOSSARY_ENTRIES) {
      expect(ids.has(entry.id)).toBe(false);
      ids.add(entry.id);
      expect(entry.intuition.length).toBeGreaterThan(20);
      expect(entry.formal.length).toBeGreaterThan(5);
      expect(entry.projectContext.length).toBeGreaterThan(20);
    }
  });
});
