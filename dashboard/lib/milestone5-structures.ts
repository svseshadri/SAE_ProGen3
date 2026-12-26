import fs from "fs";
import path from "path";
import { getMilestone5Gly193, getMilestone5bVal213 } from "./data-loader";
import type { Milestone5StructureRecord, Milestone5bStructureRecord } from "./schemas";

const STRICT_ID_RE = /^[a-z0-9_]+$/;
const REPO_ROOT = path.resolve(process.cwd(), "..");
const ALLOWED_AF3_ROOT = path.resolve(REPO_ROOT, "results/20261225/milestone5_gly193_af3");
const ALLOWED_M5B_AF3_ROOT = path.resolve(REPO_ROOT, "results/20261225/milestone5b_val213_af3");

export type Milestone5StructureResult =
  | {
      ok: true;
      record: Milestone5StructureRecord;
      cifData: string;
    }
  | {
      ok: false;
      status: 400 | 404;
      error: string;
    };

/**
 * Strictly validate and resolve a Milestone 5 AF3 structure ID against the
 * generated allowlist (milestone5_gly193.json). Never writes any file to disk
 * and rejects path traversal or unknown IDs with 400/404.
 */
export function resolveMilestone5Structure(rawStructureId: string): Milestone5StructureResult {
  const structureId = String(rawStructureId ?? "").trim();

  if (
    !structureId ||
    structureId.length > 80 ||
    structureId.includes("..") ||
    structureId.includes("/") ||
    structureId.includes("\\") ||
    structureId.includes("\0") ||
    !STRICT_ID_RE.test(structureId)
  ) {
    return {
      ok: false,
      status: 400,
      error: "Invalid Milestone 5 structure identifier.",
    };
  }

  const m5 = getMilestone5Gly193();
  if (!m5 || !Array.isArray(m5.structures)) {
    return {
      ok: false,
      status: 404,
      error: "Milestone 5 structural index is not available.",
    };
  }

  const record = m5.structures.find((s) => s.structure_id === structureId);
  if (!record) {
    return {
      ok: false,
      status: 404,
      error: `Unknown Milestone 5 structure ID: ${structureId}`,
    };
  }

  // Enforce strict confinement inside results/20261225/milestone5_gly193_af3/
  const resolvedPath = path.resolve(REPO_ROOT, record.cif_rel_path);
  const relToRoot = path.relative(ALLOWED_AF3_ROOT, resolvedPath);
  if (
    relToRoot.startsWith("..") ||
    path.isAbsolute(relToRoot) ||
    !resolvedPath.endsWith(".cif")
  ) {
    return {
      ok: false,
      status: 400,
      error: "Resolved structure path violates allowlist boundary.",
    };
  }

  if (!fs.existsSync(resolvedPath)) {
    return {
      ok: false,
      status: 404,
      error: `Local AF3 .cif artifact not found on disk for ${structureId}.`,
    };
  }

  const cifData = fs.readFileSync(resolvedPath, "utf-8");
  return { ok: true, record, cifData };
}

export type Milestone5bStructureResult =
  | {
      ok: true;
      record: Milestone5bStructureRecord;
      cifData: string;
    }
  | {
      ok: false;
      status: 400 | 404;
      error: string;
    };

/**
 * Strictly validate and resolve a Milestone 5B (Val213 z[6413]) AF3 structure ID
 * against milestone5b_val213.json. Read-only; zero files written inside dashboard/.
 */
export function resolveMilestone5bStructure(rawStructureId: string): Milestone5bStructureResult {
  const structureId = String(rawStructureId ?? "").trim();

  if (
    !structureId ||
    structureId.length > 80 ||
    structureId.includes("..") ||
    structureId.includes("/") ||
    structureId.includes("\\") ||
    structureId.includes("\0") ||
    !STRICT_ID_RE.test(structureId)
  ) {
    return {
      ok: false,
      status: 400,
      error: "Invalid Milestone 5B structure identifier.",
    };
  }

  const m5b = getMilestone5bVal213();
  if (!m5b || !Array.isArray(m5b.structures)) {
    return {
      ok: false,
      status: 404,
      error: "Milestone 5B structural index is not available.",
    };
  }

  const record = m5b.structures.find((s) => s.structure_id === structureId);
  if (!record) {
    return {
      ok: false,
      status: 404,
      error: `Unknown Milestone 5B structure ID: ${structureId}`,
    };
  }

  const resolvedPath = path.resolve(REPO_ROOT, record.cif_rel_path);
  const relToRoot = path.relative(ALLOWED_M5B_AF3_ROOT, resolvedPath);
  if (
    relToRoot.startsWith("..") ||
    path.isAbsolute(relToRoot) ||
    !resolvedPath.endsWith(".cif")
  ) {
    return {
      ok: false,
      status: 400,
      error: "Resolved structure path violates allowlist boundary.",
    };
  }

  if (!fs.existsSync(resolvedPath)) {
    return {
      ok: false,
      status: 404,
      error: `Local AF3 .cif artifact not found on disk for ${structureId}.`,
    };
  }

  const cifData = fs.readFileSync(resolvedPath, "utf-8");
  return { ok: true, record, cifData };
}
