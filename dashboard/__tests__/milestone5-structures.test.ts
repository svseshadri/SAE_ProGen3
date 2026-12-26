import { describe, expect, it } from "vitest";
import { getDataSourceManifest, getMilestone5Gly193, getMilestone5bVal213 } from "../lib/data-loader";
import { resolveMilestone5Structure, resolveMilestone5bStructure } from "../lib/milestone5-structures";
import { Milestone5Gly193DataSchema, Milestone5bVal213DataSchema } from "../lib/schemas";

describe("Milestone 5 Gly193 AF3 Data & Allowlisted Structure API", () => {
  it("validates milestone5_gly193.json schema and 84-fold completeness", () => {
    const raw = getMilestone5Gly193();
    expect(raw).not.toBeNull();
    const parsed = Milestone5Gly193DataSchema.parse(raw);

    expect(parsed.target_latent_id).toBe(22583);
    expect(parsed.design.n_total_af3_structures).toBe(84);
    expect(parsed.design.n_generated_sequences).toBe(80);
    expect(parsed.design.n_wt_references).toBe(4);
    expect(parsed.structures).toHaveLength(84);

    const backbones = new Set(parsed.structures.map((s) => s.accession));
    expect(backbones).toEqual(new Set(["P00760", "P00766", "O19045", "P25155"]));

    // Every structure must have valid 1-indexed catalytic & 35-AA window coordinates
    for (const s of parsed.structures) {
      expect(s.window_end_1idx - s.window_start_1idx).toBe(34);
      expect(s.gly193_1idx).toBe(s.window_start_1idx);
      expect(s.ser195_1idx).toBe(s.gly193_1idx + 2);
      expect(s.s1_189_1idx).toBe(s.ser195_1idx - 6);
      expect(s.cif_rel_path.startsWith("results/20261225/milestone5_gly193_af3/")).toBe(true);
      expect(s.cif_rel_path.endsWith(".cif")).toBe(true);
    }
  });

  it("logs Milestone 5 canonical summaries in data_source_manifest.json with reserved_cohort_opened=false", () => {
    const manifest = getDataSourceManifest();
    expect(manifest).not.toBeNull();
    expect(manifest?.reserved_cohort_opened).toBe(false);

    const paths = new Set((manifest?.sources ?? []).map((s) => s.path));
    expect(paths.has("results/summaries/milestone5_gly193_af3/milestone5_gly193_sequences.csv")).toBe(true);
    expect(paths.has("results/summaries/milestone5_gly193_af3/gly193_af3_structural_metrics.csv")).toBe(true);
    expect(paths.has("results/summaries/milestone5_gly193_af3/gly193_af3_scorecard.json")).toBe(true);
  });

  it("serves valid allowlisted AF3 .cif structure directly from local read-only path", () => {
    const res = resolveMilestone5Structure("p00766_target_minus8s_s0");
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.record.accession).toBe("P00766");
      expect(res.record.condition).toBe("target_minus8s");
      expect(res.record.seed_idx).toBe(0);
      expect(res.cifData.length).toBeGreaterThan(1000);
      expect(res.cifData).toContain("data_");
    }
  });

  it("rejects unknown structure IDs with 404", () => {
    const res = resolveMilestone5Structure("p99999_unknown_s0");
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.status).toBe(404);
    }
  });

  it("rejects path-traversal and malformed IDs with 400", () => {
    const malicious = [
      "../etc/passwd",
      "..%2f..%2fetc%2fpasswd",
      "p00766_wt_ref/../../secret",
      "p00766\\wt_ref",
      "P00766_WT_REF", // uppercase rejected by strict [a-z0-9_]+ allowlist
      "p00766;rm -rf /",
      "",
      "   ",
    ];
    for (const id of malicious) {
      const res = resolveMilestone5Structure(id);
      expect(res.ok).toBe(false);
      if (!res.ok) {
        expect(res.status).toBe(400);
      }
    }
  });
});

describe("Milestone 5B Val213 z[6413] Data & Allowlisted Structure API", () => {
  it("validates milestone5b_val213.json schema and 84-fold completeness", () => {
    const raw = getMilestone5bVal213();
    expect(raw).not.toBeNull();
    const parsed = Milestone5bVal213DataSchema.parse(raw);

    expect(parsed.target_latent_id).toBe(6413);
    expect(parsed.selected_pareto_alpha).toBe(8);
    expect(parsed.stage1_frontier).toHaveLength(13);
    expect(parsed.design.n_total_af3_structures).toBe(84);
    expect(parsed.structures).toHaveLength(84);

    for (const s of parsed.structures) {
      expect(s.window_end_1idx - s.window_start_1idx).toBe(24);
      expect(s.val213_1idx).toBe(s.window_start_1idx);
      expect(s.ser214_1idx).toBe(s.val213_1idx + 1);
      expect(s.trp215_1idx).toBe(s.val213_1idx + 2);
      expect(s.gly216_1idx).toBe(s.val213_1idx + 3);
      expect(s.cif_rel_path.startsWith("results/20261225/milestone5b_val213_af3/")).toBe(true);
      expect(s.cif_rel_path.endsWith(".cif")).toBe(true);
    }
  });

  it("logs Milestone 5B summaries in data_source_manifest.json with reserved_cohort_opened=false", () => {
    const manifest = getDataSourceManifest();
    expect(manifest).not.toBeNull();
    expect(manifest?.reserved_cohort_opened).toBe(false);

    const paths = new Set((manifest?.sources ?? []).map((s) => s.path));
    expect(paths.has("results/summaries/milestone5b_val213_af3/val213_frontier_dose_sweep.csv")).toBe(true);
    expect(paths.has("results/summaries/milestone5b_val213_af3/val213_frontier_scorecard.json")).toBe(true);
    expect(paths.has("results/summaries/milestone5b_val213_af3/milestone5b_val213_sequences.csv")).toBe(true);
    expect(paths.has("results/summaries/milestone5b_val213_af3/val213_af3_structural_metrics.csv")).toBe(true);
    expect(paths.has("results/summaries/milestone5b_val213_af3/val213_af3_scorecard.json")).toBe(true);
  });

  it("serves valid allowlisted Milestone 5B AF3 .cif structure and rejects traversal/unknown IDs", () => {
    const okRes = resolveMilestone5bStructure("p00766_target_minus8s_s0");
    expect(okRes.ok).toBe(true);
    if (okRes.ok) {
      expect(okRes.record.accession).toBe("P00766");
      expect(okRes.record.condition).toBe("target_minus8s");
      expect(okRes.record.seed_idx).toBe(0);
      expect(okRes.cifData).toContain("data_");
    }

    const notFound = resolveMilestone5bStructure("p99999_unknown_s0");
    expect(notFound.ok).toBe(false);
    if (!notFound.ok) expect(notFound.status).toBe(404);

    for (const bad of ["../etc/passwd", "p00766_wt_ref/../../secret", "P00766_WT_REF", ""]) {
      const badRes = resolveMilestone5bStructure(bad);
      expect(badRes.ok).toBe(false);
      if (!badRes.ok) expect(badRes.status).toBe(400);
    }
  });
});
