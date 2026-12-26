import { describe, expect, it } from "vitest";
import {
  computeSequenceAlignmentDiff,
  formatPlainTextAlignmentDiff,
  type SequenceLandmark,
} from "../lib/sequence-alignment-diff";
import {
  getMilestone5Gly193,
  getMilestone5bVal213,
  getPhase2bL4L6,
} from "../lib/data-loader";

const S1_LANDMARKS: SequenceLandmark[] = [
  { pos1Idx: 189, shortLabel: "189", fullName: "S1 Pocket pos 189", chymPos: "189", role: "target" },
  { pos1Idx: 191, shortLabel: "C191", fullName: "Disulfide Cys191", chymPos: "191", role: "collateral" },
  { pos1Idx: 195, shortLabel: "S195", fullName: "Catalytic Ser195", chymPos: "195", role: "collateral" },
];

describe("computeSequenceAlignmentDiff", () => {
  it("handles identical sequences with 100% identity and zero mutation chips", () => {
    const seq = "LEGGKDSCQGDSGGPV";
    const diff = computeSequenceAlignmentDiff(seq, seq, 184, S1_LANDMARKS);
    expect(diff.nTotal).toBe(seq.length);
    expect(diff.nIdentical).toBe(seq.length);
    expect(diff.nSubstitutions).toBe(0);
    expect(diff.nIndels).toBe(0);
    expect(diff.identityPct).toBeCloseTo(100.0);
    expect(diff.keyMutations).toHaveLength(0);
    expect(diff.columns.every((c) => c.matchChar === "|")).toBe(true);
  });

  it("detects substitutions and extracts key-site mutation chips with roles", () => {
    const ref = "LEGGKDSCQGDSGGPV"; // 184..199: D189 (idx 5), C191 (idx 7), S195 (idx 11)
    const steered = "LEGGKSSAQGDAGGPV"; // D189S, C191A, S195A
    const diff = computeSequenceAlignmentDiff(ref, steered, 184, S1_LANDMARKS);
    expect(diff.nSubstitutions).toBe(3);
    expect(diff.nIndels).toBe(0);
    expect(diff.nIdentical).toBe(ref.length - 3);
    expect(diff.keyMutations.map((k) => k.chip)).toEqual(["D189S", "C191A", "S195A"]);
    expect(diff.keyMutations[0].role).toBe("target");
    expect(diff.keyMutations[1].role).toBe("collateral");
    expect(diff.keyMutations[2].role).toBe("collateral");

    const txt = formatPlainTextAlignmentDiff(diff, "Baseline", "L4+L6", 184, 199);
    expect(txt).toContain("Baseline");
    expect(txt).toContain("L4+L6");
    expect(txt).toContain("×");
  });

  it("handles length mismatches with indel gap markers", () => {
    const ref = "VSWGSGCA";
    const steered = "VSWGS";
    const diff = computeSequenceAlignmentDiff(ref, steered, 213, []);
    expect(diff.nTotal).toBe(8);
    expect(diff.nIdentical).toBe(5);
    expect(diff.nIndels).toBe(3);
    expect(diff.nSubstitutions).toBe(0);
    expect(diff.columns.slice(5).every((c) => c.matchChar === "-" && c.steeredAA === "-")).toBe(true);
  });

  it("verifies all three generated AF3 datasets populate non-empty window_sequence fields", () => {
    const m5 = getMilestone5Gly193();
    const m5b = getMilestone5bVal213();
    const p2b = getPhase2bL4L6();
    expect(m5?.structures.every((s) => s.window_sequence.length > 0 && s.window_start === s.window_start_1idx)).toBe(true);
    expect(m5b?.structures.every((s) => s.window_sequence.length > 0 && s.window_start === s.window_start_1idx)).toBe(true);
    expect(p2b?.structures.every((s) => s.window_sequence.length > 0 && s.window_start === s.window_start_1idx)).toBe(true);
  });
});
