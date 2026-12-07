// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Giancarlo Erra - Altaire Limited

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SearchResult } from "../../src/types.js";

// ── Mocks for the tool handlers ─────────────────────────────────────────
// The search and context services are mocked, so no handler call reaches Qdrant.

const T0 = Date.parse("2026-12-07T18:07:00.000Z");
let now = T0;

const mockSearchChunks = vi.fn();
const mockSearchMultipleCollections = vi.fn();
const mockIndexAllArtifacts = vi.fn();
const mockArtifactConfig = vi.fn();
const mockGetCollectionInfo = vi.fn();

vi.mock("../../src/services/docker.js", () => ({
  ensureQdrantReady: vi.fn(async () => ({ pulled: false, started: false })),
}));

vi.mock("../../src/services/qdrant.js", () => ({
  searchChunks: (...args: unknown[]) => mockSearchChunks(...(args as [])),
  searchMultipleCollections: (...args: unknown[]) => mockSearchMultipleCollections(...(args as [])),
  getCollectionInfo: (...args: unknown[]) => mockGetCollectionInfo(...(args as [])),
  getProjectMetadata: vi.fn(async () => null),
  loadProjectEffectiveProfile: vi.fn(async () => null),
  loadContextMetadata: vi.fn(async () => null),
}));

vi.mock("../../src/config.js", () => ({
  collectionName: vi.fn(() => "test-collection"),
  contextCollectionName: vi.fn(() => "context_test"),
  projectIdFromPath: vi.fn(() => "test-project-id"),
  resolveLinkedCollections: vi.fn(() => [
    { name: "codebase_abc123", label: "my-project" },
    { name: "codebase_def456", label: "shared-lib" },
  ]),
}));

vi.mock("../../src/services/code-graph.js", () => ({
  getGraphStatus: vi.fn(async () => null),
  isGraphBuilderStale: vi.fn(() => false),
}));

vi.mock("../../src/services/watcher.js", () => ({
  ensureWatcherStarted: vi.fn(),
  isWatching: vi.fn(() => false),
  isWatchedByAnyProcess: vi.fn(async () => false),
}));

vi.mock("../../src/services/lock.js", () => ({
  holdsProjectLock: vi.fn(() => false),
  isProjectIdentityLocked: vi.fn(async () => false),
  acquireIdentityLock: vi.fn(async () => true),
  releaseIdentityLock: vi.fn(async () => {}),
  holdsIdentityLock: vi.fn(() => false),
  getLockHolderPid: vi.fn(async () => null),
}));

vi.mock("../../src/services/context-artifacts.js", () => ({
  loadConfig: (...args: unknown[]) => mockArtifactConfig(...(args as [])),
  getArtifactStatusSummary: vi.fn(async () => null),
  indexAllArtifacts: (...args: unknown[]) => mockIndexAllArtifacts(...(args as [])),
  ensureArtifactsIndexed: vi.fn(async () => ({ reindexed: [], upToDate: [], errors: [] })),
  removeAllArtifacts: vi.fn(async () => {}),
  searchArtifacts: vi.fn(async () => []),
}));

// ── Imports (after mocks) ────────────────────────────────────────────────

import {
  noteOperation,
  noteSearch,
  type OperationLine,
  operationClass,
  packageDir,
  type SearchLine,
} from "../../src/services/analytics.js";
import { ensureArtifactsIndexed, searchArtifacts } from "../../src/services/context-artifacts.js";
import { getIndexingProgress, type IndexingCompleted, type IndexingProgress, publishCompletion } from "../../src/services/indexer.js";
import { logger } from "../../src/services/logger.js";
import { handleContextTool } from "../../src/tools/context-tools.js";
import { handleQueryTool } from "../../src/tools/query-tools.js";

const MODEL = "mlx-community/Qwen3-Embedding-4B-4bit-DWQ";

function completed(overrides: Partial<IndexingCompleted> = {}): IndexingCompleted {
  return {
    type: "incremental-update",
    completedAt: Date.parse("2026-12-07T18:04:23.873Z"),
    durationMs: 1500,
    filesProcessed: 2,
    chunksCreated: 5,
    ...overrides,
  };
}

function readOperations(project: string): Array<Record<string, unknown>> {
  const file = path.join(packageDir(project, MODEL), "operations.jsonl");
  return existsSync(file) ? readFileSync(file, "utf8").trimEnd().split("\n").map((line) => JSON.parse(line)) : [];
}

function operationLine(overrides: Partial<OperationLine> = {}): OperationLine {
  return {
    ts: "2026-12-07T18:04:22.373Z",
    op: "incremental",
    duration_ms: 1500,
    files_processed: 2,
    chunks_created: 5,
    added: 3,
    updated: 1,
    removed: 0,
    cancelled: false,
    error: null,
    ...overrides,
  };
}

describe("analytics", () => {
  let root: string;

  beforeEach(() => {
    root = mkdtempSync(path.join(tmpdir(), "socraticode-analytics-"));
    vi.stubEnv("MLX_ROUTER_ANALYTICS_ROOT", root);
    vi.stubEnv("EMBEDDING_MODEL", MODEL);
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
    rmSync(root, { recursive: true, force: true });
  });

  describe("packageDir", () => {
    it("builds the same package directory as mlx-router", () => {
      const dir = packageDir("/tmp/foo/../proj", MODEL, "/tmp/analytics");
      expect(dir).toBe("/tmp/analytics/proj-29ccbcbc/mlx-community__Qwen3-Embedding-4B-4bit-DWQ");
    });

    it("names the segment root when the project is the filesystem root", () => {
      const dir = packageDir("/", "org/model", "/tmp/analytics");
      expect(dir).toBe("/tmp/analytics/root-8a5edab2/org__model");
    });

    it("hashes the normalized absolute path without resolving symlinks", () => {
      // /tmp is a symlink to /private/tmp on macOS; realpath would change the hash.
      const dir = packageDir(path.join(root, "nested", "..", "proj"), "m", "/tmp/analytics");
      const expected = createHash("sha256")
        .update(path.resolve(root, "proj"), "utf8")
        .digest("hex")
        .slice(0, 8);
      expect(dir).toBe(`/tmp/analytics/proj-${expected}/m`);
    });

    it("uses the env root by default", () => {
      expect(packageDir("/tmp/proj", MODEL)).toBe(path.join(root, "proj-29ccbcbc", "mlx-community__Qwen3-Embedding-4B-4bit-DWQ"));
    });
  });

  describe("operationClass", () => {
    it("classifies index and update from points and hashes", () => {
      expect(operationClass("index", 0, 0)).toBe("full-index");
      expect(operationClass("index", null, 0)).toBe("full-index");
      expect(operationClass("index", 4, 0)).toBe("reindex");
      expect(operationClass("update", 4, 3)).toBe("incremental");
      expect(operationClass("update", 0, 0)).toBe("full-index");
      expect(operationClass("update", 4, 0)).toBe("reindex");
    });

    it("falls back by the points rule when the update has no hashes", () => {
      expect(operationClass("update", null, 0)).toBe("full-index");
      expect(operationClass("update", 4, null)).toBe("reindex");
    });
  });

  describe("noteOperation and noteSearch", () => {
    beforeEach(() => {
      vi.stubEnv("MLX_ROUTER_ANALYTICS", "1");
    });

    it("appends an operation and a search without truncating", () => {
      noteOperation("/tmp/proj", operationLine({ op: "full-index", added: null, updated: null, removed: null }));
      noteOperation("/tmp/proj", operationLine({ ts: "2026-12-07T18:05:00.000Z", op: "reindex" }));

      const dir = packageDir("/tmp/proj", MODEL);
      const operations = readFileSync(path.join(dir, "operations.jsonl"), "utf8").trimEnd().split("\n");
      expect(operations).toHaveLength(2);
      const [first, second] = operations.map((line) => JSON.parse(line));
      expect(first).toEqual({
        ts: "2026-12-07T18:04:22.373Z",
        project: "/tmp/proj",
        model: MODEL,
        op: "full-index",
        duration_ms: 1500,
        files_processed: 2,
        chunks_created: 5,
        added: null,
        updated: null,
        removed: null,
        cancelled: false,
        error: null,
      });
      expect(second.op).toBe("reindex");
      expect(second.ts).toBe("2026-12-07T18:05:00.000Z");

      const search: SearchLine = {
        ts: "2026-12-07T18:06:00.000Z",
        query: "lock",
        duration_ms: 12,
        limit: 10,
        file_filter: null,
        language_filter: null,
        filtered_out: 1,
        hits: [
          {
            relative_path: "src/a.kt",
            start_line: 1,
            end_line: 2,
            language: "kotlin",
            score: 0.5,
            content: "fun a()",
          },
        ],
      };
      noteSearch("/tmp/proj", search);
      noteSearch("/tmp/proj", { ...search, query: "", hits: [] });

      const searches = readFileSync(path.join(dir, "searches.jsonl"), "utf8").trimEnd().split("\n");
      expect(searches).toHaveLength(2);
      expect(JSON.parse(searches[0])).toEqual({ ts: search.ts, project: "/tmp/proj", model: MODEL, ...search });
      expect(JSON.parse(searches[1]).hits).toEqual([]);
    });

    it("stores the model as null when EMBEDDING_MODEL is unset", () => {
      vi.stubEnv("EMBEDDING_MODEL", "");
      delete process.env.EMBEDDING_MODEL;

      noteOperation("/tmp/proj", operationLine());
      noteSearch("/tmp/proj", {
        ts: "2026-12-07T18:06:00.000Z",
        query: "lock",
        duration_ms: 12,
        limit: 10,
        file_filter: null,
        language_filter: null,
        filtered_out: 0,
        hits: [],
      });

      const dir = packageDir("/tmp/proj", "null");
      for (const name of ["operations.jsonl", "searches.jsonl"]) {
        expect(JSON.parse(readFileSync(path.join(dir, name), "utf8"))).toMatchObject({ model: null });
      }
    });

    it("keeps context_reindexed only when the pass touched artifacts", () => {
      noteOperation("/tmp/proj", operationLine({ op: "context-index", context_reindexed: 1 }));

      const dir = packageDir("/tmp/proj", MODEL);
      const line = JSON.parse(readFileSync(path.join(dir, "operations.jsonl"), "utf8"));
      expect(line.context_reindexed).toBe(1);
    });

    it("logs a failed append instead of throwing", () => {
      const warn = vi.spyOn(logger, "warn").mockImplementation(() => {});
      const stderr = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
      // A regular file where the package directory has to be makes mkdir fail.
      const blocker = path.join(root, "proj-29ccbcbc");
      writeFileSync(blocker, "not a directory");

      expect(() => noteOperation("/tmp/proj", operationLine())).not.toThrow();
      expect(() => noteSearch("/tmp/proj", {
        ts: "2026-12-07T18:06:00.000Z",
        query: "lock",
        duration_ms: 12,
        limit: 10,
        file_filter: null,
        language_filter: null,
        filtered_out: 0,
        hits: [],
      })).not.toThrow();
      expect(warn).toHaveBeenCalledTimes(2);
      expect(warn.mock.calls[0][0]).toContain("analytics append failed");
      const failures = stderr.mock.calls
        .map((call) => String(call[0]))
        .filter((line) => line.startsWith("analytics append failed:"));
      expect(failures).toHaveLength(2);
      expect(failures[0]).toMatch(/^analytics append failed: .+\n$/);
      expect(existsSync(path.join(blocker, "operations.jsonl"))).toBe(false);
    });

    it("still does not throw when stderr rejects the failure line", () => {
      vi.spyOn(logger, "warn").mockImplementation(() => {});
      vi.spyOn(process.stderr, "write").mockImplementation(() => {
        throw new Error("stderr closed");
      });

      expect(() => noteOperation("/tmp/proj", operationLine())).not.toThrow();
    });

    it("does nothing for a flag that is not exactly 1", () => {
      vi.stubEnv("MLX_ROUTER_ANALYTICS", "true");
      noteOperation("/tmp/proj", operationLine());
      noteSearch("/tmp/proj", {
        ts: "2026-12-07T18:06:00.000Z",
        query: "lock",
        duration_ms: 12,
        limit: 10,
        file_filter: null,
        language_filter: null,
        filtered_out: 0,
        hits: [],
      });
      expect(existsSync(path.join(root, "proj-29ccbcbc"))).toBe(false);
    });
  });

  it("writes nothing when the env flag is off", () => {
    delete process.env.MLX_ROUTER_ANALYTICS;

    noteOperation("/tmp/proj", operationLine());
    noteSearch("/tmp/proj", {
      ts: "2026-12-07T18:06:00.000Z",
      query: "lock",
      duration_ms: 12,
      limit: 10,
      file_filter: null,
      language_filter: null,
      filtered_out: 0,
      hits: [],
    });

    expect(existsSync(path.join(root, "proj-29ccbcbc"))).toBe(false);
  });

  describe("codebase_search", () => {
    const PROJECT = path.resolve("/tmp/test-project");
    const HIT: SearchResult = {
      filePath: "/tmp/test-project/src/a.kt",
      relativePath: "src/a.kt",
      content: "fun a()",
      startLine: 1,
      endLine: 2,
      language: "kotlin",
      score: 0.5,
    };

    function readSearches(): Array<Record<string, unknown>> {
      const file = path.join(packageDir(PROJECT, MODEL), "searches.jsonl");
      return existsSync(file) ? readFileSync(file, "utf8").trimEnd().split("\n").map((line) => JSON.parse(line)) : [];
    }

    beforeEach(() => {
      vi.stubEnv("MLX_ROUTER_ANALYTICS", "1");
      now = T0;
      vi.spyOn(Date, "now").mockImplementation(() => now);
    });

    it("keeps hit content and writes an empty hit list", async () => {
      mockSearchChunks.mockImplementationOnce(async () => {
        now = T0 + 12;
        return [HIT, { ...HIT, relativePath: "src/b.kt", score: 0.01 }];
      });
      mockSearchChunks.mockImplementationOnce(async () => {
        now += 12;
        return [];
      });

      const first = await handleQueryTool("codebase_search", { projectPath: PROJECT, query: "lock", minScore: 0.5 });
      now = T0 + 1000;
      const second = await handleQueryTool("codebase_search", { projectPath: PROJECT, query: "lock" });

      expect(first).toContain("fun a()");
      expect(readSearches()).toEqual([
        {
          ts: "2026-12-07T18:07:00.000Z",
          project: PROJECT,
          model: MODEL,
          query: "lock",
          duration_ms: 12,
          limit: null,
          file_filter: null,
          language_filter: null,
          filtered_out: 1,
          hits: [
            {
              relative_path: "src/a.kt",
              start_line: 1,
              end_line: 2,
              language: "kotlin",
              score: 0.5,
              content: "fun a()",
            },
          ],
        },
        expect.objectContaining({ ts: "2026-12-07T18:07:01.000Z", duration_ms: 12, filtered_out: 0, hits: [] }),
      ]);
      expect(second).toContain("No results found");
    });

    it("stores the requested limit and filters and rounds the duration", async () => {
      mockSearchChunks.mockImplementationOnce(async () => {
        now = T0 + 12.6;
        return [HIT];
      });

      await handleQueryTool("codebase_search", {
        projectPath: PROJECT,
        query: "lock",
        limit: 5,
        fileFilter: "src/a.kt",
        languageFilter: "kotlin",
      });

      const [line] = readSearches();
      expect(line).toMatchObject({ duration_ms: 13, limit: 5, file_filter: "src/a.kt", language_filter: "kotlin" });
      expect(mockSearchChunks).toHaveBeenCalledWith("test-collection", "lock", 5, "src/a.kt", "kotlin");
    });

    it("records a linked search from its own results", async () => {
      mockSearchMultipleCollections.mockImplementationOnce(async () => {
        now = T0 + 12;
        return [{ ...HIT, project: "my-project" }];
      });

      await handleQueryTool("codebase_search", { projectPath: PROJECT, query: "lock", includeLinked: true });

      expect(readSearches()).toHaveLength(1);
      expect(readSearches()[0].hits).toEqual([
        { relative_path: "src/a.kt", start_line: 1, end_line: 2, language: "kotlin", score: 0.5, content: "fun a()" },
      ]);
    });

    it("writes no line when the search throws", async () => {
      mockSearchChunks.mockRejectedValueOnce(new Error("qdrant down"));

      await expect(handleQueryTool("codebase_search", { projectPath: PROJECT, query: "lock" })).rejects.toThrow("qdrant down");

      expect(readSearches()).toEqual([]);
    });

    it("keeps the tool result when the append fails", async () => {
      vi.spyOn(logger, "warn").mockImplementation(() => {});
      // A directory where the searches file has to be makes the append fail.
      const blocker = path.join(packageDir(PROJECT, MODEL), "searches.jsonl");
      mkdirSync(blocker, { recursive: true });
      mockSearchChunks.mockResolvedValueOnce([HIT]);

      const output = await handleQueryTool("codebase_search", { projectPath: PROJECT, query: "lock" });

      expect(output).toContain("fun a()");
      expect(logger.warn).toHaveBeenCalledWith("analytics append failed", expect.objectContaining({ file: blocker }));
    });
  });

  describe("codebase_context_search", () => {
    const PROJECT = path.resolve("/tmp/test-project");

    function readSearches(): Array<Record<string, unknown>> {
      const file = path.join(packageDir(PROJECT, MODEL), "searches.jsonl");
      return existsSync(file) ? readFileSync(file, "utf8").trimEnd().split("\n").map((line) => JSON.parse(line)) : [];
    }

    function readContextLines(): Array<Record<string, unknown>> {
      return readOperations(PROJECT).filter((line) => line.op === "context-index");
    }

    beforeEach(() => {
      vi.stubEnv("MLX_ROUTER_ANALYTICS", "1");
      now = T0;
      vi.spyOn(Date, "now").mockImplementation(() => now);
      mockArtifactConfig.mockResolvedValue({ artifacts: [{ name: "schema", type: "file", path: "docs/schema.sql" }] });
      mockGetCollectionInfo.mockResolvedValue({ pointsCount: 3, status: "green" });
      mockIndexAllArtifacts.mockResolvedValue({ indexed: [], errors: [] });
    });

    afterEach(() => {
      vi.mocked(ensureArtifactsIndexed).mockReset();
      vi.mocked(ensureArtifactsIndexed).mockResolvedValue({ reindexed: [], upToDate: [], errors: [] });
      vi.mocked(searchArtifacts).mockReset();
      vi.mocked(searchArtifacts).mockResolvedValue([]);
    });

    it("records the first-search index pass and an empty search", async () => {
      mockIndexAllArtifacts.mockImplementationOnce(async () => {
        now = T0 + 30;
        return { indexed: [{ name: "schema", chunksIndexed: 4 }], errors: [] };
      });
      mockGetCollectionInfo.mockResolvedValue(null);
      vi.mocked(searchArtifacts).mockImplementationOnce(async () => {
        now = T0 + 45;
        return [];
      });

      const output = await handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users" });

      expect(output).toContain('No results found for "users"');
      expect(readContextLines()).toEqual([
        expect.objectContaining({ op: "context-index", duration_ms: 30, context_reindexed: 1, error: null }),
      ]);
      expect(readSearches()).toEqual([{
        ts: "2026-12-07T18:07:00.030Z",
        project: PROJECT,
        model: MODEL,
        query: "users",
        duration_ms: 15,
        limit: null,
        file_filter: null,
        language_filter: null,
        filtered_out: 0,
        hits: [],
      }]);
    });

    it("records the stale pass as 0 and the hits the filter kept", async () => {
      vi.mocked(ensureArtifactsIndexed).mockResolvedValueOnce({ reindexed: [], upToDate: ["schema"], errors: [] });
      vi.mocked(searchArtifacts).mockResolvedValueOnce([
        { relativePath: "docs/schema.sql", content: "create table users", startLine: 3, endLine: 9, language: "sql", score: 0.9 },
        { relativePath: "docs/schema.sql", content: "drop table", startLine: 20, endLine: 20, language: "sql", score: 0.1 },
      ]);

      const output = await handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users", limit: 5, minScore: 0.5 });

      expect(output).toContain("(1 additional result below score threshold");
      expect(readContextLines()).toEqual([
        expect.objectContaining({ op: "context-index", duration_ms: 0, context_reindexed: 0, error: null }),
      ]);
      expect(readSearches()).toEqual([
        expect.objectContaining({
          duration_ms: 0,
          limit: 5,
          file_filter: null,
          language_filter: null,
          filtered_out: 1,
          hits: [{ relative_path: "docs/schema.sql", start_line: 3, end_line: 9, language: "sql", score: 0.9, content: "create table users" }],
        }),
      ]);
    });

    it("writes an empty hit list when every hit is filtered out", async () => {
      vi.mocked(searchArtifacts).mockResolvedValueOnce([
        { relativePath: "docs/schema.sql", content: "drop table", startLine: 20, endLine: 20, language: "sql", score: 0.1 },
      ]);

      const output = await handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users", minScore: 0.5 });

      expect(output).toContain("No results above score threshold 0.50");
      expect(readSearches()).toEqual([expect.objectContaining({ filtered_out: 1, hits: [] })]);
    });

    it("records returned artifact errors without dropping the indexed count", async () => {
      mockGetCollectionInfo.mockResolvedValue(null);
      mockIndexAllArtifacts.mockResolvedValueOnce({
        indexed: [{ name: "schema", chunksIndexed: 1 }],
        errors: [{ name: "api", error: "missing" }],
      });
      vi.mocked(searchArtifacts).mockResolvedValueOnce([]);

      await handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users" });

      expect(readContextLines()).toEqual([expect.objectContaining({
        op: "context-index",
        context_reindexed: 1,
        error: "api: missing",
      })]);
    });

    it("records staleness errors without dropping the reindexed count", async () => {
      vi.mocked(ensureArtifactsIndexed).mockResolvedValueOnce({
        reindexed: ["schema"],
        upToDate: [],
        errors: [{ name: "api", error: "missing" }, { name: "notes", error: "denied" }],
      });
      vi.mocked(searchArtifacts).mockResolvedValueOnce([]);

      await handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users" });

      expect(readContextLines()).toEqual([expect.objectContaining({
        context_reindexed: 1,
        error: "api: missing; notes: denied",
      })]);
    });

    it("writes no search line when the index pass or the search throws", async () => {
      mockGetCollectionInfo.mockResolvedValue(null);
      mockIndexAllArtifacts.mockRejectedValueOnce(new Error("lock held"));
      await expect(handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users" })).rejects.toThrow("lock held");

      vi.mocked(searchArtifacts).mockRejectedValueOnce(new Error("qdrant down"));
      await expect(handleContextTool("codebase_context_search", { projectPath: PROJECT, query: "users" })).rejects.toThrow("qdrant down");

      expect(readSearches()).toEqual([]);
    });
  });

  describe("codebase_context_index", () => {
    const PROJECT = path.resolve("/tmp/test-project");

    function readContextLines(): Array<Record<string, unknown>> {
      return readOperations(PROJECT).filter((line) => line.op === "context-index");
    }

    beforeEach(() => {
      vi.stubEnv("MLX_ROUTER_ANALYTICS", "1");
      now = T0;
      vi.spyOn(Date, "now").mockImplementation(() => now);
      mockArtifactConfig.mockResolvedValue({ artifacts: [{ name: "schema", type: "file", path: "docs/schema.sql" }] });
    });

    it("records a standalone context index", async () => {
      mockIndexAllArtifacts.mockImplementationOnce(async () => {
        now = T0 + 20;
        return { indexed: [{ name: "schema", chunksIndexed: 4 }], errors: [] };
      });

      const output = await handleContextTool("codebase_context_index", { projectPath: PROJECT });

      expect(output).toContain("Context Artifacts — Indexing Complete");
      expect(readContextLines()).toEqual([
        {
          ts: "2026-12-07T18:07:00.000Z",
          project: PROJECT,
          model: MODEL,
          op: "context-index",
          duration_ms: 20,
          files_processed: null,
          chunks_created: null,
          added: null,
          updated: null,
          removed: null,
          cancelled: null,
          error: null,
          context_reindexed: 1,
        },
      ]);
    });

    it("stores context_reindexed 0 and the artifact errors when the pass wrote nothing", async () => {
      mockIndexAllArtifacts.mockResolvedValueOnce({
        indexed: [],
        errors: [{ name: "schema", error: "unreadable" }, { name: "api", error: "missing" }],
      });

      await handleContextTool("codebase_context_index", { projectPath: PROJECT });

      expect(readContextLines()).toEqual([expect.objectContaining({
        op: "context-index",
        duration_ms: 0,
        context_reindexed: 0,
        error: "schema: unreadable; api: missing",
      })]);
    });

    it("writes no line when there is no artifact config or the pass throws", async () => {
      mockArtifactConfig.mockResolvedValueOnce(null);
      await handleContextTool("codebase_context_index", { projectPath: PROJECT });

      mockIndexAllArtifacts.mockRejectedValueOnce(new Error("lock held"));
      await expect(handleContextTool("codebase_context_index", { projectPath: PROJECT })).rejects.toThrow("lock held");

      expect(readContextLines()).toEqual([]);
    });
  });

  describe("publishCompletion", () => {
    beforeEach(() => {
      vi.stubEnv("MLX_ROUTER_ANALYTICS", "1");
    });

    it("publishes the analytics op and leaves incremental off a fallback", () => {
      const startedAt = Date.parse("2026-12-07T18:04:22.373Z");
      publishCompletion(root, { type: "full-index", startedAt, filesTotal: 0, filesProcessed: 0, phase: "done", analyticsOp: "reindex" }, completed());
      // An update that fell back to the full index carries no op of its own.
      publishCompletion(path.join(root, "fallback"), { type: "incremental-update", startedAt, filesTotal: 0, filesProcessed: 0, phase: "done" }, completed());

      expect(readOperations(path.join(root, "fallback"))).toEqual([]);
      expect(readOperations(root)).toEqual([{
        ts: "2026-12-07T18:04:22.373Z",
        project: root,
        model: MODEL,
        op: "reindex",
        duration_ms: 1500,
        files_processed: 2,
        chunks_created: 5,
        added: null,
        updated: null,
        removed: null,
        cancelled: false,
        error: null,
      }]);
    });

    it("records the update counts, the artifacts and a cancellation", () => {
      const startedAt = Date.parse("2026-12-07T18:04:22.373Z");
      const progress: IndexingProgress = {
        type: "incremental-update",
        startedAt,
        filesTotal: 0,
        filesProcessed: 2,
        phase: "done",
        analyticsOp: "incremental",
        contextReindexed: 1,
      };
      publishCompletion(root, progress, completed({ added: 3, updated: 1, removed: 0 }));
      // A cancellation before the artifact pass has no artifact count to report.
      publishCompletion(root, { ...progress, contextReindexed: undefined }, completed({ added: 1, updated: 0, removed: 0, cancelled: true, error: "Cancelled by user" }));

      expect(readOperations(root)).toEqual([
        {
          ts: "2026-12-07T18:04:22.373Z",
          project: root,
          model: MODEL,
          op: "incremental",
          duration_ms: 1500,
          files_processed: 2,
          chunks_created: 5,
          added: 3,
          updated: 1,
          removed: 0,
          cancelled: false,
          error: null,
          context_reindexed: 1,
        },
        expect.objectContaining({ op: "incremental", added: 1, cancelled: true, error: "Cancelled by user" }),
      ]);
      expect(readOperations(root)[1]).not.toHaveProperty("context_reindexed");
    });

    it("publishes context_reindexed 0 on a full index", () => {
      const startedAt = Date.parse("2026-12-07T18:04:22.373Z");
      publishCompletion(root, { type: "full-index", startedAt, filesTotal: 0, filesProcessed: 0, phase: "done", analyticsOp: "full-index", contextReindexed: 0 }, completed());

      expect(readOperations(root)).toEqual([expect.objectContaining({ op: "full-index", context_reindexed: 0 })]);
    });

    it("keeps accumulated counts on a failed completion", () => {
      const startedAt = Date.parse("2026-12-07T18:04:22.373Z");
      publishCompletion(root, {
        type: "full-index",
        startedAt,
        filesTotal: 4,
        filesProcessed: 3,
        phase: "storing index",
        analyticsOp: "reindex",
      }, completed({
        type: "full-index",
        filesProcessed: 3,
        chunksCreated: 7,
        error: "Qdrant upsert failed",
      }));
      publishCompletion(root, {
        type: "incremental-update",
        startedAt,
        filesTotal: 4,
        filesProcessed: 3,
        phase: "indexing context artifacts",
        analyticsOp: "incremental",
        contextReindexed: 0,
      }, completed({
        filesProcessed: 3,
        chunksCreated: 4,
        added: 1,
        updated: 2,
        removed: 0,
        error: "schema: unreadable",
      }));

      expect(readOperations(root)).toEqual([
        {
          ts: "2026-12-07T18:04:22.373Z",
          project: root,
          model: MODEL,
          op: "reindex",
          duration_ms: 1500,
          files_processed: 3,
          chunks_created: 7,
          added: null,
          updated: null,
          removed: null,
          cancelled: false,
          error: "Qdrant upsert failed",
        },
        {
          ts: "2026-12-07T18:04:22.373Z",
          project: root,
          model: MODEL,
          op: "incremental",
          duration_ms: 1500,
          files_processed: 3,
          chunks_created: 4,
          added: 1,
          updated: 2,
          removed: 0,
          cancelled: false,
          error: "schema: unreadable",
          context_reindexed: 0,
        },
      ]);
    });

    it("writes nothing while the flag is off", () => {
      delete process.env.MLX_ROUTER_ANALYTICS;

      publishCompletion(root, { type: "full-index", startedAt: 0, filesTotal: 0, filesProcessed: 0, phase: "done", analyticsOp: "full-index" }, completed());

      expect(existsSync(packageDir(root, MODEL))).toBe(false);
    });

    it("imports the indexer without starting an index", () => {
      expect(getIndexingProgress(root)).toBeNull();
    });
  });
});
