import { spawn } from "node:child_process";
import { promises as fs } from "node:fs";
import path from "node:path";
import { ModelOutput, PipelineRunInput, PipelineRunResult, PromptTemplate } from "./models";
import { getPipelinePreset } from "./pipelines";
import { getVocabularyById } from "./vocabularies";
import { getProviderApiKey } from "./health";
import { buildRegistryEntries, buildRegistryYaml } from "./registry-builder";
import { createHash } from "node:crypto";

const REPO_ROOT = process.env.FAME_REPO_ROOT
  ? path.resolve(process.env.FAME_REPO_ROOT)
  : path.resolve(process.cwd(), "..");

const PYTHON = process.env.FAME_PYTHON ?? "python";

const scriptForPreset: Record<string, string> = {
  "nonrag-single": "scripts/run_ss_nonrag.py",
  "nonrag-iterative": "scripts/run_is_nonrag.py",
  "rag-single": "scripts/run_ss_rag.py",
  "rag-iterative": "scripts/run_is_rag.py"
};

// Core-metamodel STRUCTURAL track — fame_web default across all presets.
// SS presets use the single-pass prompt. IS presets use the single-pass
// prompt for iteration 1 and the iterated-variant prompt for iterations
// 2..N (the IS pipeline scripts already implement this switch).
// The feature-model prompts remain on disk and are still used by the
// legacy FM CLI workflow via config/fame.yaml; fame_web does not surface
// them.
const CORE_STRUCTURE_PROMPT = "prompts/core_structure_metamodel_extraction.txt";
const CORE_STRUCTURE_ITER_PROMPT = "prompts/core_structure_metamodel_extraction_iterated.txt";

const ITERATIVE_PRESETS = new Set(["nonrag-iterative", "rag-iterative"]);

export type PromptSelection = { initial: string; iter?: string };

const defaultPromptsForPreset: Record<string, PromptSelection> = {
  "nonrag-single": { initial: CORE_STRUCTURE_PROMPT },
  "nonrag-iterative": { initial: CORE_STRUCTURE_PROMPT, iter: CORE_STRUCTURE_ITER_PROMPT },
  "rag-single": { initial: CORE_STRUCTURE_PROMPT },
  "rag-iterative": { initial: CORE_STRUCTURE_PROMPT, iter: CORE_STRUCTURE_ITER_PROMPT },
};

export const promptCatalog: PromptTemplate[] = [
  {
    id: "core-structure-metamodel-extraction",
    label: "Core Structure Metamodel — extraction",
    path: CORE_STRUCTURE_PROMPT,
    formalism: "core-metamodel",
    description:
      "Structural SystemModel extraction (Component / DataConcept / Interface / Relationship / ConstraintRule). Produces JSON conforming to the core metamodel; behavioural elements out of scope. Takes {{DOMAIN}}, {{DOMAIN_VOCABULARY}}, {{ARTEFACTS_REGISTRY}}, {{CONTEXT}}.",
  },
  {
    id: "core-structure-metamodel-extraction-iterated",
    label: "Core Structure Metamodel — iterated refinement",
    path: CORE_STRUCTURE_ITER_PROMPT,
    formalism: "core-metamodel",
    description:
      "Iterated variant used by IS-RAG / IS-NonRAG from iteration 2 onward. Refines the previous iteration's JSON (injected as {{PRIOR_STRUCTURE_MODEL}}) against the same artefacts.",
  },
];

export function getPromptById(id: string): PromptTemplate | undefined {
  return promptCatalog.find((p) => p.id === id);
}

export function defaultPromptsForPipeline(pipelineId: string): PromptSelection {
  return defaultPromptsForPreset[pipelineId] ?? { initial: CORE_STRUCTURE_PROMPT };
}

// Retained so existing callers keep compiling; returns the initial prompt.
export function defaultPromptForPipeline(pipelineId: string): string {
  return defaultPromptsForPipeline(pipelineId).initial;
}

export class PipelineError extends Error {
  constructor(
    message: string,
    readonly context: { workspaceDir: string; exitCode?: number }
  ) {
    super(message);
    this.name = "PipelineError";
  }
}

export interface PipelineRunner {
  run(input: PipelineRunInput): Promise<PipelineRunResult>;
}

class SubprocessRunner implements PipelineRunner {
  async run(input: PipelineRunInput): Promise<PipelineRunResult> {
    const preset = getPipelinePreset(input.run.pipelineId);
    if (!preset) {
      throw new PipelineError(`Unknown pipeline preset: ${input.run.pipelineId}`, {
        workspaceDir: input.workspaceDir
      });
    }
    const script = scriptForPreset[preset.id];
    if (!script) {
      throw new PipelineError(`No script mapped for preset: ${preset.id}`, {
        workspaceDir: input.workspaceDir
      });
    }

    await fs.mkdir(input.workspaceDir, { recursive: true });
    const chunksDir = path.join(input.workspaceDir, "chunks");
    const outputDir = path.join(input.workspaceDir, "output");
    await fs.mkdir(chunksDir, { recursive: true });
    await fs.mkdir(outputDir, { recursive: true });

    const resolvePrompt = (p: string): string =>
      path.isAbsolute(p) ? p : path.resolve(REPO_ROOT, p);

    const promptSnapshot = path.join(input.workspaceDir, "prompt.txt");
    await fs.copyFile(resolvePrompt(input.promptPath), promptSnapshot);

    // Snapshot the iterated prompt too, when the preset is iterative.
    // The IS pipeline scripts accept --initial-prompt-path/--iter-prompt-path
    // (single-pass SS scripts consume --prompt-path).
    const isIterative = ITERATIVE_PRESETS.has(preset.id);
    let iterPromptSnapshot: string | undefined;
    if (isIterative && input.iterPromptPath) {
      iterPromptSnapshot = path.join(input.workspaceDir, "prompt.iter.txt");
      await fs.copyFile(resolvePrompt(input.iterPromptPath), iterPromptSnapshot);
    }

    // Use only the files selected into this bundle. This keeps the registry,
    // frozen evidence, and pipeline input aligned with the pre-run preview.
    const selectedFileIds = new Set(input.bundle.selectedArtefactPaths);
    const selectedSystem = input.system ? {
      ...input.system,
      files: input.system.files.filter((file) => selectedFileIds.has(file.id))
    } : undefined;
    if (input.system && selectedSystem && selectedSystem.files.length === 0) {
      throw new PipelineError("This bundle has no selected system artefacts.", { workspaceDir: input.workspaceDir });
    }

    // ── ARTEFACTS_REGISTRY — auto-build from selected system files and drop
    //    a YAML snapshot next to the prompt, so the run is fully
    //    reproducible from just the workspace directory.
    let artefactsRegistryPath: string | undefined;
    if (selectedSystem) {
      artefactsRegistryPath = path.join(input.workspaceDir, "artefacts_registry.yaml");
      await fs.writeFile(artefactsRegistryPath, buildRegistryYaml(selectedSystem), "utf8");
      // Keep evidence immutable for later provenance validation, even when a
      // user edits or removes an artefact after this run has completed.
      const artefactsSnapshotDir = path.join(input.workspaceDir, "artefacts");
      await fs.mkdir(artefactsSnapshotDir, { recursive: true });
      const registryEntries = buildRegistryEntries(selectedSystem);
      const manifest = await Promise.all(selectedSystem.files.map(async (file, index) => {
        const target = path.join(artefactsSnapshotDir, `${file.id}-${file.filename}`);
        const content = await fs.readFile(file.storedPath);
        await fs.writeFile(target, content);
        // Carry the per-page index sidecar (produced by maybeIndexPdfPages at
        // upload time) into the snapshot so page-locator verification can run
        // against immutable evidence, not the mutable source artefact.
        try {
          const sidecar = await fs.readFile(`${file.storedPath}.pages.json`);
          await fs.writeFile(`${target}.pages.json`, sidecar);
        } catch {
          // Missing sidecar is fine — non-PDF or PDF that failed to index.
        }
        return {
          id: registryEntries[index]?.id,
          fileId: file.id,
          filename: file.filename,
          snapshotPath: target,
          sha256: createHash("sha256").update(content).digest("hex")
        };
      }));
      await fs.writeFile(path.join(input.workspaceDir, "artefacts_manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
    }

    // ── DOMAIN_VOCABULARY — look up the built-in / custom vocab file
    //    the system was configured with; leave undefined otherwise.
    let domainVocabularyPath: string | undefined;
    if (input.system?.vocabularyId) {
      const vocab = await getVocabularyById(input.system.vocabularyId);
      if (vocab) {
        domainVocabularyPath = path.join(input.workspaceDir, "domain_vocabulary.yaml");
        await fs.copyFile(vocab.path, domainVocabularyPath);
      }
    }

    const args: string[] = [
      script,
      "--chunks-dir", chunksDir,
      "--root-feature", input.rootFeature ?? "System",
      "--domain", input.domain ?? "generic",
      "--run-tag", input.run.id,
      "--repeats", String(input.run.runCount),
    ];
    if (isIterative) {
      args.push("--initial-prompt-path", promptSnapshot);
      if (iterPromptSnapshot) args.push("--iter-prompt-path", iterPromptSnapshot);
    } else {
      args.push("--prompt-path", promptSnapshot);
    }
    if (artefactsRegistryPath) args.push("--artefacts-registry", artefactsRegistryPath);
    if (domainVocabularyPath) args.push("--domain-vocabulary", domainVocabularyPath);

    const logsPath = path.join(input.workspaceDir, "logs.jsonl");
    const logStream = await fs.open(logsPath, "a");

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONPATH: REPO_ROOT,
      FAME_OUTPUT_DIR: outputDir,
      FAME_RUN_ID: input.run.id,
      FAME_LLM_PROVIDER: input.run.llm?.provider ?? "anthropic",
      FAME_LLM_MODEL: input.run.llm?.model ?? "claude-sonnet-4-6",
      FAME_LLM_TEMPERATURE: String(input.run.llm?.temperature ?? 0.2)
    };
    if (input.run.llm?.provider === "ollama") {
      env.OLLAMA_LLM_MODEL = input.run.llm.model;
      const key = getProviderApiKey("ollama");
      if (key) env.OLLAMA_API_KEY = key;
    }
    if (input.run.llm?.provider === "openai") {
      const key = getProviderApiKey("openai");
      if (key) env.OPENAI_API_KEY = key;
    }
    if (input.run.llm?.provider === "anthropic") {
      const key = getProviderApiKey("anthropic");
      if (key) env.ANTHROPIC_API_KEY = key;
    }
    if (input.run.llm?.provider === "gemini") {
      const key = getProviderApiKey("gemini");
      if (key) env.GEMINI_API_KEY = key;
    }
    if (selectedSystem) {
      const selectedInputDir = path.join(input.workspaceDir, "selected-artefacts");
      await fs.mkdir(selectedInputDir, { recursive: true });
      for (const file of selectedSystem.files) {
        await fs.copyFile(file.storedPath, path.join(selectedInputDir, file.filename));
      }
      env.FAME_INPUT_FILES_DIR = selectedInputDir;
    } else if (input.systemFilesDir) {
      env.FAME_INPUT_FILES_DIR = input.systemFilesDir;
    }

    const cliCommand = [PYTHON, ...args].join(" ");
    const started = Date.now();
    await logStream.write(
      JSON.stringify({ t: started, s: "system", line: `spawn: ${cliCommand}` }) + "\n"
    );

    const proc = spawn(PYTHON, args, { cwd: REPO_ROOT, env });

    let stdoutBuffer = "";
    let progressWrite = Promise.resolve();
    const append = (stream: "stdout" | "stderr") => (chunk: Buffer) => {
      const text = chunk.toString();
      logStream.write(
        JSON.stringify({ t: Date.now(), s: stream, line: text }) + "\n"
      );
      if (stream !== "stdout" || !input.onCandidateCompleted) return;
      stdoutBuffer += text;
      const lines = stdoutBuffer.split("\n");
      stdoutBuffer = lines.pop() ?? "";
      for (const line of lines) {
        const match = /^FAME_WEB_PROGRESS candidate_completed=(\d+)$/.exec(line.trim());
        if (!match) continue;
        const completed = Number(match[1]);
        progressWrite = progressWrite
          .then(() => input.onCandidateCompleted?.(completed))
          .catch(() => { /* Progress persistence must not interrupt the pipeline. */ });
      }
    };
    proc.stdout.on("data", append("stdout"));
    proc.stderr.on("data", append("stderr"));

    const exitCode: number = await new Promise((resolve, reject) => {
      proc.on("error", reject);
      proc.on("close", (code) => resolve(code ?? -1));
    });
    await progressWrite;

    await logStream.write(
      JSON.stringify({
        t: Date.now(),
        s: "system",
        line: `exit ${exitCode} in ${Date.now() - started}ms`
      }) + "\n"
    );
    await logStream.close();

    if (exitCode !== 0) {
      throw new PipelineError(`Pipeline exited with code ${exitCode}`, {
        workspaceDir: input.workspaceDir,
        exitCode
      });
    }

    const candidatesDir = path.join(outputDir, "candidates");
    let candidateOutputPaths: string[] = [];
    try {
      candidateOutputPaths = (await fs.readdir(candidatesDir))
        .filter((name) => /^candidate-\d+\.json$/.test(name))
        .sort()
        .map((name) => path.join(candidatesDir, name));
    } catch {
      // The contract check below turns a missing candidate directory into a
      // clear run failure rather than silently completing without a model.
    }
    if (candidateOutputPaths.length === 0) {
      throw new PipelineError("Pipeline completed without producing any candidate JSON files.", {
        workspaceDir: input.workspaceDir,
        exitCode
      });
    }
    const candidateOutputs: PipelineRunResult["candidateOutputs"] = [];
    for (const candidatePath of candidateOutputPaths) {
      try {
        const parsed = JSON.parse(await fs.readFile(candidatePath, "utf8")) as unknown;
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("not an object");
        const producerPath = candidatePath.replace(/\.json$/, ".producer.json");
        let producer: { llmProvider: string; llmModel: string } = {
          llmProvider: input.run.llm?.provider ?? "anthropic",
          llmModel: input.run.llm?.model ?? "unknown"
        };
        try {
          const parsedProducer = JSON.parse(await fs.readFile(producerPath, "utf8")) as unknown;
          if (parsedProducer && typeof parsedProducer === "object") {
            const p = parsedProducer as Record<string, unknown>;
            producer = {
              llmProvider: typeof p.llmProvider === "string" ? p.llmProvider : producer.llmProvider,
              llmModel: typeof p.llmModel === "string" ? p.llmModel : producer.llmModel
            };
          }
        } catch {
          // Older scripts may not emit a sidecar; retain an explicit unknown value.
        }
        candidateOutputs.push({ modelJson: parsed as Record<string, unknown>, ...producer });
      } catch {
        throw new PipelineError(`Candidate output is not valid JSON: ${candidatePath}`, {
          workspaceDir: input.workspaceDir,
          exitCode
        });
      }
    }

    const outputPath = candidateOutputPaths[0];
    const output = candidateOutputs[0].modelJson as ModelOutput;

    return {
      output,
      outputPath,
      cliCommand,
      exitCode,
      workspaceDir: input.workspaceDir,
      candidateOutputPaths,
      candidateOutputs
    };
  }
}

export const runner: PipelineRunner = new SubprocessRunner();

export function runWorkspaceDir(runId: string): string {
  return path.join(process.cwd(), "storage", "runs", runId);
}
