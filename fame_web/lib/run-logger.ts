import { promises as fs } from "node:fs";
import path from "node:path";

export type LlmCallLogEvent = {
  runId: string;
  systemId: string;
  pipelineId: string;
  vocabularyId?: string | null;
  event: "started" | "completed" | "failed";
  at: string;
  exitCode?: number;
};

export type PreflightBlockedLogEvent = {
  runId: string;
  pipelineId: string;
  event: "preflight.blocked";
  at: string;
  failedChecks: { name: string; detail?: string }[];
};

async function appendJsonl(fileName: string, payload: unknown): Promise<void> {
  const logsDir = path.join(process.cwd(), "storage", "logs");
  await fs.mkdir(logsDir, { recursive: true });
  await fs.appendFile(path.join(logsDir, fileName), `${JSON.stringify(payload)}\n`, "utf8");
}

export async function appendLlmCallLog(event: LlmCallLogEvent): Promise<void> {
  await appendJsonl("llm-calls.jsonl", event);
}

export async function appendPreflightBlockedLog(event: PreflightBlockedLogEvent): Promise<void> {
  await appendJsonl("llm-calls.jsonl", event);
}
