import Link from "next/link";
import { readFile } from "node:fs/promises";
import path from "node:path";
import type { Route } from "next";
import { notFound } from "next/navigation";
import { RunTabs } from "@/components/RunTabs";
import { RunExecutor } from "@/components/RunExecutor";
import { getBundle, getRun, getSystem } from "@/lib/storage";

export default async function RunDetailPage({
  params
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const run = await getRun(id);
  if (!run) notFound();

  const bundle = await getBundle(run.bundleId);
  const system = bundle?.sourceType === "system" && bundle.sourceId
    ? await getSystem(bundle.sourceId)
    : undefined;

  const done = run.status === "completed" || run.status === "failed";
  let promptSnapshot: { initial: string; iterative?: string; source: "snapshot" } | undefined;
  let registrySnapshot: string | undefined;
  if (run.workspaceDir) {
    try {
      const initial = await readFile(path.join(run.workspaceDir, "prompt.txt"), "utf8");
      let iterative: string | undefined;
      try { iterative = await readFile(path.join(run.workspaceDir, "prompt.iter.txt"), "utf8"); } catch { /* single-stage run */ }
      promptSnapshot = { initial, iterative, source: "snapshot" };
    } catch {
      // The prompt has not yet been snapshotted, or this is a legacy run.
    }
    try { registrySnapshot = await readFile(path.join(run.workspaceDir, "artefacts_registry.yaml"), "utf8"); } catch { /* not yet snapshotted, or legacy run */ }
  }

  return (
    <div className="stack">
      <section className="panel stack">
        <p className="eyebrow">Run</p>
        <h2>{run.id}</h2>
        <p className="muted">
          Source: {bundle?.repoKey ?? run.bundleId} · Status: {run.status}
        </p>
        {run.cliCommand ? (
          <div className="panel">
            <h3>Pipeline invocation</h3>
            <pre className="codeBlock" style={{ overflowX: "auto" }}>
              <code>{run.cliCommand}</code>
            </pre>
            {run.workspaceDir ? (
              <p className="muted" style={{ fontSize: "0.78rem" }}>
                Workspace: {run.workspaceDir}
              </p>
            ) : null}
          </div>
        ) : <p className="muted">No pipeline invocation recorded yet.</p>}
      </section>

      <RunExecutor initialRun={run} />
      <RunTabs run={run} promptSnapshot={promptSnapshot} registrySnapshot={registrySnapshot} />

      <div className="panel row spaceBetween" style={{ alignItems: "center" }}>
        <Link href={`/runs/new?bundleId=${run.bundleId}` as Route} className="button secondary">
          Configure pipeline
        </Link>
        {done && system ? (
          <Link href={`/systems/${system.id}?tab=candidates` as Route} className="button primary">
            View candidates in {system.name} →
          </Link>
        ) : <span />}
      </div>
    </div>
  );
}
