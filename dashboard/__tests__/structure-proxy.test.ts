import { describe, expect, it, vi } from "vitest";
import fs from "fs";
import path from "path";
import { NextRequest } from "next/server";
import {
  defaultStructureCache,
  normalizeAccession,
  resolveStructure,
  StructureLruCache,
} from "../lib/structure-proxy";
import { GET } from "../app/api/structures/[accession]/route";

describe("Zero-disk /api/structures/[accession] proxy", () => {
  it("validates UniProtKB accession format strictly and rejects invalid inputs", () => {
    expect(normalizeAccession("q5u405")).toBe("Q5U405");
    expect(normalizeAccession("P00760")).toBe("P00760");
    expect(normalizeAccession("A0A024RBG1")).toBe("A0A024RBG1");
    expect(normalizeAccession("P00760-1")).toBe("P00760-1");

    expect(normalizeAccession("")).toBeNull();
    expect(normalizeAccession("../etc/passwd")).toBeNull();
    expect(normalizeAccession("INVALID!")).toBeNull();
    expect(normalizeAccession("123456")).toBeNull();
    expect(normalizeAccession("foo")).toBeNull();
  });

  it("enforces bounded in-memory LRU eviction and refreshes recency on get()", () => {
    const lru = new StructureLruCache(3);
    const makeEntry = (id: string) => ({
      data: `ATOM ${id}`,
      format: "pdb" as const,
      source: "alphafold" as const,
      structureId: id,
      uniprotExactNumbering: true,
    });

    lru.set("A1", makeEntry("AF-A1-F1"));
    lru.set("A2", makeEntry("AF-A2-F1"));
    lru.set("A3", makeEntry("AF-A3-F1"));
    expect(lru.size).toBe(3);

    // Touch A1 so A2 becomes oldest
    expect(lru.get("A1")?.structureId).toBe("AF-A1-F1");
    lru.set("A4", makeEntry("AF-A4-F1"));

    expect(lru.size).toBe(3);
    expect(lru.has("A2")).toBe(false);
    expect(lru.has("A1")).toBe(true);
    expect(lru.has("A3")).toBe(true);
    expect(lru.has("A4")).toBe(true);
  });

  it("resolves AlphaFold DB dynamically via prediction API without hardcoded version filenames", async () => {
    const cache = new StructureLruCache(10);
    const calledUrls: string[] = [];

    const mockFetch = vi.fn(async (url: string) => {
      calledUrls.push(url);
      if (url === "https://alphafold.ebi.ac.uk/api/prediction/Q5U405") {
        return new Response(
          JSON.stringify([
            {
              entryId: "AF-Q5U405-F1",
              pdbUrl: "https://alphafold.ebi.ac.uk/files/AF-Q5U405-F1-model_v6.pdb",
              cifUrl: "https://alphafold.ebi.ac.uk/files/AF-Q5U405-F1-model_v6.cif",
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url === "https://alphafold.ebi.ac.uk/files/AF-Q5U405-F1-model_v6.pdb") {
        return new Response("HEADER    ALPHAFOLD MODEL\nATOM      1  N   MET A   1\nEND\n", { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });

    const first = await resolveStructure("Q5U405", { cache, fetchImpl: mockFetch });
    expect(first.ok).toBe(true);
    if (first.ok) {
      expect(first.cacheHit).toBe(false);
      expect(first.entry.source).toBe("alphafold");
      expect(first.entry.format).toBe("pdb");
      expect(first.entry.structureId).toBe("AF-Q5U405-F1");
      expect(first.entry.uniprotExactNumbering).toBe(true);
    }

    // Second call hits in-memory LRU with zero network requests
    const second = await resolveStructure("q5u405", { cache, fetchImpl: mockFetch });
    expect(second.ok).toBe(true);
    if (second.ok) {
      expect(second.cacheHit).toBe(true);
    }
    expect(calledUrls).toHaveLength(2);
  });

  it("falls back to RCSB PDB when AlphaFold DB returns 404 and marks uniprotExactNumbering=false", async () => {
    const cache = new StructureLruCache(10);

    const mockFetch = vi.fn(async (url: string) => {
      if (url.startsWith("https://alphafold.ebi.ac.uk/api/prediction/")) {
        return new Response("Not Found", { status: 404 });
      }
      if (url === "https://search.rcsb.org/rcsbsearch/v2/query") {
        return new Response(
          JSON.stringify({ result_set: [{ identifier: "4I8H", score: 1.0 }] }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url === "https://files.rcsb.org/download/4I8H.pdb") {
        return new Response("HEADER    TRYPSIN\nATOM      1  N   ILE A  16\nEND\n", { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });

    const res = await resolveStructure("P00760", { cache, fetchImpl: mockFetch });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.entry.source).toBe("rcsb");
      expect(res.entry.format).toBe("pdb");
      expect(res.entry.structureId).toBe("4I8H");
      expect(res.entry.uniprotExactNumbering).toBe(false);
    }
  });

  it("returns 404 when neither AlphaFold DB nor RCSB PDB contains a structure", async () => {
    const cache = new StructureLruCache(10);
    const mockFetch = vi.fn(async () => new Response("Not Found", { status: 404 }));

    const res = await resolveStructure("P99999", { cache, fetchImpl: mockFetch });
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.status).toBe(404);
    }
  });

  it("performs strictly zero disk writes and returns required route headers", async () => {
    const proxySrc = fs.readFileSync(path.resolve(process.cwd(), "lib/structure-proxy.ts"), "utf-8");
    const routeSrc = fs.readFileSync(
      path.resolve(process.cwd(), "app/api/structures/[accession]/route.ts"),
      "utf-8"
    );
    expect(proxySrc).not.toMatch(/from\s+["'](?:node:)?fs["']/);
    expect(routeSrc).not.toMatch(/from\s+["'](?:node:)?fs["']/);

    const writeSyncSpy = vi.spyOn(fs, "writeFileSync");
    const writeAsyncSpy = vi.spyOn(fs.promises, "writeFile");

    // Bad accession returns 400 JSON
    const badRes = await GET(new NextRequest("http://127.0.0.1:3000/api/structures/bad!"), {
      params: Promise.resolve({ accession: "bad!" }),
    });
    expect(badRes.status).toBe(400);

    // Seed default cache for deterministic route header test without live network dependency
    defaultStructureCache.set("P00760", {
      data: "HEADER    MOCK TRYPSIN\nEND\n",
      format: "pdb",
      source: "alphafold",
      structureId: "AF-P00760-F1",
      uniprotExactNumbering: true,
    });
    const okRes = await GET(new NextRequest("http://127.0.0.1:3000/api/structures/P00760"), {
      params: Promise.resolve({ accession: "P00760" }),
    });
    expect(okRes.status).toBe(200);
    expect(okRes.headers.get("Cache-Control")).toBe("public, max-age=86400");
    expect(okRes.headers.get("X-Structure-Source")).toBe("alphafold");
    expect(okRes.headers.get("X-Structure-Format")).toBe("pdb");
    expect(okRes.headers.get("X-Structure-Id")).toBe("AF-P00760-F1");
    expect(okRes.headers.get("X-Uniprot-Numbering")).toBe("true");
    defaultStructureCache.clear();

    expect(writeSyncSpy).not.toHaveBeenCalled();
    expect(writeAsyncSpy).not.toHaveBeenCalled();
    writeSyncSpy.mockRestore();
    writeAsyncSpy.mockRestore();
  });
});
