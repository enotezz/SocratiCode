// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Giancarlo Erra - Altaire Limited

import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  noteOperation,
  noteSearch,
  type OperationLine,
  operationClass,
  packageDir,
  type SearchLine,
} from "../../src/services/analytics.js";
import { getIndexingProgress, type IndexingCompleted, type IndexingProgress, publishCompletion } from "../../src/services/indexer.js";
import { logger } from "../../src/services/logger.js";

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
      expect(existsSync(path.join(blocker, "operations.jsonl"))).toBe(false);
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
