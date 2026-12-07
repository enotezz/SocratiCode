// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Giancarlo Erra - Altaire Limited
/**
 * Indexing analytics: append-only JSONL records written next to the mlx-router
 * records for the same project and model, so one week can be compared across
 * both processes. Nothing is written unless MLX_ROUTER_ANALYTICS is exactly "1".
 */

import { createHash } from "node:crypto";
import { appendFileSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import path from "node:path";
import { logger } from "./logger.js";

export type OperationClass = "full-index" | "reindex" | "incremental";

/** An operation line as stored, minus the `project` and `model` that noteOperation adds. */
export interface OperationLine {
  /** Start of the run, UTC. Stored unchanged. */
  ts: string;
  op: OperationClass | "context-index";
  duration_ms: number;
  files_processed: number | null;
  chunks_created: number | null;
  added: number | null;
  updated: number | null;
  removed: number | null;
  cancelled: boolean | null;
  error: string | null;
  /** Present only when the pass touched context artifacts. */
  context_reindexed?: number;
}

export interface AnalyticsHit {
  relative_path: string;
  start_line: number;
  end_line: number;
  language: string;
  score: number;
  content: string;
}

/** A search line as stored, minus the `project` and `model` that noteSearch adds. */
export interface SearchLine {
  ts: string;
  query: string;
  duration_ms: number;
  limit: number | null;
  file_filter: string | null;
  language_filter: string | null;
  filtered_out: number;
  hits: AnalyticsHit[];
}

const DEFAULT_ROOT = path.join(homedir(), ".local", "share", "mlx-router", "analytics");
const OPERATIONS_FILE = "operations.jsonl";
const SEARCHES_FILE = "searches.jsonl";

function defaultRoot(): string {
  return process.env.MLX_ROUTER_ANALYTICS_ROOT || DEFAULT_ROOT;
}

/**
 * `{root}/{basename}-{sha256(normalized path)[:8]}/{model slug}`.
 * Mirrors mlx-router's `package_dir`: path.resolve, no symlink resolution.
 */
export function packageDir(project: string, model: string | null, root?: string): string {
  // posixpath.normpath("/") is "/", whose basename is empty; the router uses "root".
  const absolute = path.resolve(project);
  const segment = path.basename(absolute) || "root";
  const hash = createHash("sha256").update(absolute, "utf8").digest("hex").slice(0, 8);
  const slug = model === null ? "null" : model.replaceAll("/", "__");
  return path.join(root || defaultRoot(), `${segment}-${hash}`, slug);
}

/**
 * Decided at the start of a run: an index classifies by existing points, an
 * update only counts as incremental while it diffs an existing hash set and
 * otherwise falls back to the same points rule.
 */
export function operationClass(
  kind: "index" | "update",
  pointsCount: number | null,
  hashCount: number,
): OperationClass {
  if (kind === "update" && pointsCount && hashCount > 0) {
    return "incremental";
  }
  return pointsCount ? "reindex" : "full-index";
}

function append(project: string, file: string, line: Record<string, unknown>): void {
  if (process.env.MLX_ROUTER_ANALYTICS !== "1") return;

  const model = process.env.EMBEDDING_MODEL || null;
  const target = path.join(packageDir(project, model), file);
  try {
    mkdirSync(path.dirname(target), { recursive: true });
    appendFileSync(target, `${JSON.stringify({ ...line, project, model })}\n`);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    logger.warn("analytics append failed", {
      file: target,
      error: message,
    });
    // The MCP logger drops stderr once a transport is attached. This line is
    // the copy that still shows up there. A failed append must not throw.
    try {
      process.stderr.write(`analytics append failed: ${message}\n`);
    } catch {
      // A closed stderr is not a reason to fail the operation.
    }
  }
}

export function noteOperation(project: string, line: OperationLine): void {
  append(project, OPERATIONS_FILE, { ...line });
}

export function noteSearch(project: string, line: SearchLine): void {
  append(project, SEARCHES_FILE, { ...line });
}
