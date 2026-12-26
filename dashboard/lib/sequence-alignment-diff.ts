export type LandmarkRole = "target" | "collateral" | "motif";

export type SequenceLandmark = {
  /** 1-based sequence coordinate matching windowStart..windowEnd */
  pos1Idx: number;
  /** Short tick label shown above the column (e.g., "189", "G193", "S195", "C220") */
  shortLabel: string;
  /** Descriptive chymotrypsinogen landmark name for tooltip & chips */
  fullName: string;
  /** Chymotrypsinogen numbering label used in mutation chips (e.g., "189", "195") */
  chymPos: string;
  /** Role determines chip styling when mutated */
  role: LandmarkRole;
};

export type AlignmentColumn = {
  colIdx: number;
  pos1Idx: number;
  refAA: string;
  steeredAA: string;
  matchChar: "|" | "×" | "-";
  isIdentical: boolean;
  isSubstitution: boolean;
  isIndel: boolean;
  landmark: SequenceLandmark | null;
};

export type KeyMutationChip = {
  chip: string;
  pos1Idx: number;
  chymPos: string;
  fullName: string;
  refAA: string;
  steeredAA: string;
  role: LandmarkRole;
};

export type SequenceAlignmentDiffResult = {
  columns: AlignmentColumn[];
  nTotal: number;
  nIdentical: number;
  nSubstitutions: number;
  nIndels: number;
  identityPct: number;
  keyMutations: KeyMutationChip[];
};

export function computeSequenceAlignmentDiff(
  refSeq: string,
  steeredSeq: string,
  windowStart: number,
  landmarks: SequenceLandmark[] = []
): SequenceAlignmentDiffResult {
  const ref = String(refSeq ?? "").trim().toUpperCase();
  const steered = String(steeredSeq ?? "").trim().toUpperCase();
  const maxLen = Math.max(ref.length, steered.length);

  const landmarkMap = new Map<number, SequenceLandmark>();
  for (const lm of landmarks) {
    landmarkMap.set(lm.pos1Idx, lm);
  }

  const columns: AlignmentColumn[] = [];
  const keyMutations: KeyMutationChip[] = [];
  let nIdentical = 0;
  let nSubstitutions = 0;
  let nIndels = 0;

  for (let i = 0; i < maxLen; i++) {
    const pos1Idx = windowStart + i;
    const refAA = i < ref.length ? ref[i] : "-";
    const steeredAA = i < steered.length ? steered[i] : "-";
    const isIndel = refAA === "-" || steeredAA === "-";
    const isIdentical = !isIndel && refAA === steeredAA;
    const isSubstitution = !isIndel && refAA !== steeredAA;
    const matchChar: "|" | "×" | "-" = isIdentical ? "|" : isIndel ? "-" : "×";

    if (isIdentical) nIdentical++;
    else if (isIndel) nIndels++;
    else nSubstitutions++;

    const landmark = landmarkMap.get(pos1Idx) ?? null;
    columns.push({
      colIdx: i,
      pos1Idx,
      refAA,
      steeredAA,
      matchChar,
      isIdentical,
      isSubstitution,
      isIndel,
      landmark,
    });

    if (landmark && !isIdentical) {
      keyMutations.push({
        chip: `${refAA}${landmark.chymPos}${steeredAA}`,
        pos1Idx,
        chymPos: landmark.chymPos,
        fullName: landmark.fullName,
        refAA,
        steeredAA,
        role: landmark.role,
      });
    }
  }

  const identityPct = maxLen > 0 ? (100.0 * nIdentical) / maxLen : 100.0;
  return {
    columns,
    nTotal: maxLen,
    nIdentical,
    nSubstitutions,
    nIndels,
    identityPct,
    keyMutations,
  };
}

export function formatPlainTextAlignmentDiff(
  diff: SequenceAlignmentDiffResult,
  refLabel: string,
  steeredLabel: string,
  windowStart: number,
  windowEnd: number
): string {
  const refLine = diff.columns.map((c) => c.refAA).join("");
  const matchLine = diff.columns.map((c) => c.matchChar).join("");
  const steeredLine = diff.columns.map((c) => c.steeredAA).join("");
  const pad = Math.max(refLabel.length, steeredLabel.length, 7);
  const header = `# Window pos ${windowStart}-${windowEnd} (${diff.nTotal} AA) | ${diff.identityPct.toFixed(1)}% ID | ${diff.nSubstitutions} subs${diff.nIndels > 0 ? `, ${diff.nIndels} indels` : ""}`;
  return [
    header,
    `${refLabel.padEnd(pad)}  ${refLine}`,
    `${"".padEnd(pad)}  ${matchLine}`,
    `${steeredLabel.padEnd(pad)}  ${steeredLine}`,
  ].join("\n");
}
