import Link from "next/link";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { PipelineForm } from "@/components/PipelineForm";
import { pipelinePresets } from "@/lib/pipelines";
import { defaultPromptsForPipeline } from "@/lib/python-runner";
import { getBundle, getSystem } from "@/lib/storage";
import { buildRegistryYaml } from "@/lib/registry-builder";

export default async function NewRunPage({
  searchParams,
}: {
  searchParams?: Promise<{ bundleId?: string }>;
}) {
  const params = (await searchParams) ?? {};
  const bundle = params.bundleId ? await getBundle(params.bundleId) : undefined;

  if (!bundle) {
    return (
      <div className="panel stack">
        <h2>No system selected</h2>
        <p className="muted">
          Open a system, select the artefacts to include, then use
          &ldquo;Continue to pipeline selection&rdquo; from there.
        </p>
        <Link href="/systems" className="button primary">
          Go to systems
        </Link>
      </div>
    );
  }

  let systemName: string | undefined;
  let systemId: string | undefined;
  let registryPreview: string | undefined;
  if (bundle.sourceType === "system" && bundle.sourceId) {
    const system = await getSystem(bundle.sourceId);
    systemName = system?.name;
    systemId = system?.id;
    if (system) {
      const selectedFileIds = new Set(bundle.selectedArtefactPaths);
      registryPreview = buildRegistryYaml({ ...system, files: system.files.filter((file) => selectedFileIds.has(file.id)) });
    }
  }

  const repoRoot = process.env.FAME_REPO_ROOT
    ? path.resolve(process.env.FAME_REPO_ROOT)
    : path.resolve(process.cwd(), "..");
  const promptTemplates = Object.fromEntries(await Promise.all(pipelinePresets.map(async (preset) => {
    const selection = defaultPromptsForPipeline(preset.id);
    const initial = await readFile(path.resolve(repoRoot, selection.initial), "utf8");
    const iterative = selection.iter ? await readFile(path.resolve(repoRoot, selection.iter), "utf8") : undefined;
    return [preset.id, { initial, iterative, source: "template" as const }];
  })));

  return (
    <div className="stack">
      <section className="panel stack">
        <p className="eyebrow">Configure pipeline</p>
        <h2>{systemName ?? bundle.repoKey}</h2>
        <p className="muted">
          Artefacts selected: {bundle.selectedArtefactPaths.length}
        </p>
      </section>

      <PipelineForm
        bundleId={bundle.id}
        presets={pipelinePresets}
        promptTemplates={promptTemplates}
        registryPreview={registryPreview}
        backHref={systemId ? `/systems/${systemId}` : undefined}
        backLabel={systemName ?? "Back to system"}
      />
    </div>
  );
}
