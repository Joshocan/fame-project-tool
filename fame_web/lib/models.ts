export type SystemFile = {
  id: string;
  filename: string;
  storedPath: string;
  size: number;
  uploadedAt: string;
  /** User-selected semantic classification; absent means use filename detection. */
  kindOverride?: "apiDoc" | "schema" | "requirement" | "manual" | "workflowDoc" | "integrationGuide" | "profile" | "log";
};

export type SystemRecord = {
  id: string;
  name: string;
  files: SystemFile[];
  createdAt: string;
  updatedAt: string;
  /** Archived systems are retained for audit/recovery but excluded from active work. */
  archivedAt?: string | null;
  /**
   * Which DomainVocabulary this system uses to populate {{DOMAIN_VOCABULARY}}
   * in the extraction prompt. `null` / omitted → base metamodel enums only.
   */
  vocabularyId?: string | null;
  /** Domain controls which built-in/custom vocabularies can be selected. */
  domainId?: string;
};

export type SystemDeletionImpact = {
  artefactCount: number;
  bundleCount: number;
  runCount: number;
  candidateCount: number;
  trustedModelCount: number;
};

export type InstanceSetFormat = "json" | "yaml" | "csv";

export type InstanceSetRecord = {
  id: string;
  systemId: string;
  displayName: string;
  format: InstanceSetFormat;
  targetConceptIds: string[];
  includeInValidation: boolean;
  content: string;
  createdAt: string;
  updatedAt: string;
};

/**
 * A DomainVocabulary populates the extensible enums of the metamodel
 * (§4 of the core-metamodel prompt) with domain-specific values.
 * Two sources:
 *   - "builtin": ships in config/domain_vocabulary/*.yaml
 *   - "custom":  uploaded by a user, lives in fame_web/storage/vocabularies/*.yaml
 */
export type DomainVocabulary = {
  id: string;              // filename slug (also = source-of-truth id in the YAML)
  version?: string;
  displayName: string;
  domainId?: string;
  domain?: string;
  description?: string;
  path: string;            // absolute path to the YAML on disk
  source: "builtin" | "custom";
};

export type BundleRecord = {
  id: string;
  repoKey: string;
  commitSha: string;
  selectedArtefactPaths: string[];
  sourceType?: "system";
  sourceId?: string;
  createdAt: string;
};

export type PipelinePreset = {
  id: string;
  name: string;
  retrievalMode: "rag" | "non-rag";
  promptingMode: "single-stage" | "iterative";
  description: string;
};

export type ValidationSummary = {
  schemaValid: boolean;
  metamodelConformance: "pass" | "warning";
  notes: string[];
};

export type ModelOutput = {
  systemName: string;
  modelId: string;
  nodes: Array<{
    id: string;
    type: "System" | "Capability" | "DataConcept" | "Interface" | "Constraint";
    name: string;
    description: string;
  }>;
  edges: Array<{
    source: string;
    type:
      | "contains"
      | "consumes"
      | "produces"
      | "dependsOn"
      | "usesInterface"
      | "constrains";
    target: string;
    description: string;
  }>;
};

export type RunStatus =
  | "created"
  | "preprocessing"
  | "ready"
  | "running"
  | "validating"
  | "completed"
  | "failed";

export type WorkflowStepStatus = "pending" | "active" | "completed" | "failed";

export type WorkflowStep = {
  key: "preprocessing" | "construction" | "validation" | "review";
  title: string;
  status: WorkflowStepStatus;
  details: string[];
};

/** LLM choice captured when a run is created. Credentials are never stored. */
export type LlmRunConfig = {
  provider: "ollama" | "openai" | "anthropic" | "gemini";
  model: string;
  temperature: number;
};

/** Durable construction progress emitted after each candidate output is written. */
export type RunProgress = {
  totalCandidates: number;
  completedCandidates: number;
  startedAt: string;
  lastCandidateAt?: string;
  estimatedRemainingSeconds?: number;
};

export type RunRecord = {
  id: string;
  bundleId: string;
  pipelineId: string;
  runCount: number;
  progress?: RunProgress;
  llm?: LlmRunConfig;
  status: RunStatus;
  createdAt: string;
  updatedAt: string;
  steps: WorkflowStep[];
  output?: ModelOutput;
  validation?: ValidationSummary;
  graphExport?: {
    neo4jReady: boolean;
    note: string;
  };
  promptId?: string;
  promptSnapshotPath?: string;
  workspaceDir?: string;
  logsPath?: string;
  outputPath?: string;
  cliCommand?: string;
  exitCode?: number;
  errorMessage?: string;
  candidateCount?: number;
};

export type CandidateStatus =
  | "produced"
  | "shortlisted"
  | "validated"
  | "needs_repair"
  | "rejected"
  | "trusted";

export type ValidationCheckStatus = "passed" | "failed" | "warning" | "not_applicable";

export type ValidationFinding = {
  severity: "error" | "warning";
  code: string;
  message: string;
  elementId?: string;
  artefactId?: string;
  path?: string;
};

export type CandidateValidationCheck = {
  key: string;
  label: string;
  status: ValidationCheckStatus;
  summary: string;
  findings: ValidationFinding[];
};

export type CandidateValidation = {
  status: "passed" | "failed" | "warning";
  validatedAt: string;
  validatorVersion: "1";
  checks: CandidateValidationCheck[];
  errorCount: number;
  warningCount: number;
  instanceSetSnapshots?: Array<{ instanceSetId: string; displayName: string; sha256: string; path: string }>;
};

/**
 * The complete shortlist vocabulary. Only first, top_by_composite, and manual are
 * implemented in Phase 2.8; evidence, consensus, and top_k are reserved for
 * later ranking work.
 */
export type ShortlistStrategy =
  | "first"
  | "top_by_composite"
  | "manual"
  | "evidence_scoring"
  | "consensus_scoring"
  | "top_k";

export type CompositeScoreDetails = {
  version: "1";
  scoredAt: string;
  evidence: { tracePresentRate: number; labelSupportMean: number; traceSupportMean: number; evidenceScore: number };
  consensus: { applicable: boolean; elementOverlapMean: number; edgeOverlapMean: number; consensusScore: number };
  weights: { evidence: number; consensus: number };
  evidenceSource: "run_snapshot";
};

export type ShortlistDecision = {
  appliedAt: string;
  strategy: ShortlistStrategy;
  selected: boolean;
  topK?: number;
  candidatePoolSize: number;
};

export type CandidateStatusChange = {
  from: CandidateStatus;
  to: CandidateStatus;
  changedAt: string;
  changedBy: string;
  rationale?: string;
  source: "manual";
};

export type CandidateRecord = {
  id: string;
  displayName: string;
  runId: string;
  systemId: string;
  ordinal: number;
  modelJson: Record<string, unknown>;
  producedAt: string;
  exitCode: number;
  status: CandidateStatus;
  producer: {
    pipelinePresetId: string;
    llmProvider: string;
    llmModel: string;
  };
  sourceCandidateId?: string;
  proxyScore?: number;
  shortlistRank?: number;
  shortlistStrategy?: ShortlistStrategy;
  shortlistDecision?: ShortlistDecision;
  statusHistory?: CandidateStatusChange[];
  proxyScoreDetails?: ProxyScoreDetails;
  validation?: CandidateValidation;
};

export type CandidateSummary = Omit<CandidateRecord, "modelJson" | "validation">;

export type TrustedModel = {
  id: string;
  version: number;
  displayName: string;
  systemId: string;
  sourceCandidateId: string;
  sourceRunId: string;
  modelJson: Record<string, unknown>;
  validation: CandidateValidation;
  producer: CandidateRecord["producer"];
  promotedAt: string;
  promotedBy: string;
  rationale: string;
  evidence: {
    artefactRegistryFile: string;
    artefactManifestFile: string;
    promptFile: string;
    iteratedPromptFile?: string;
    vocabularyFile?: string;
    artefactsDirectory: string;
    instanceSetSnapshotsDirectory?: string;
  };
};

export type TrustedModelSummary = Omit<TrustedModel, "modelJson" | "validation" | "evidence">;

export type ReproducibilityManifest = {
  manifestVersion: "1";
  trustedModelId: string;
  trustedModelVersion: number;
  createdAt: string;
  source: { systemId: string; candidateId: string; runId: string };
  construction: { pipelinePresetId: string; llmProvider: string; llmModel: string; runCount?: number; promptId?: string };
  domain: { domainId?: string; vocabularyId?: string; vocabularyVersion?: string; vocabularySha256?: string };
  evidence: { artefactRegistrySha256: string; artefacts: Array<{ id: string; filename: string; path: string; sha256: string }>; promptSha256: string; iteratedPromptSha256?: string };
  integrity: { modelJsonSha256: string; validationSha256: string; files: Array<{ path: string; sha256: string }> };
  validation: { status: CandidateValidation["status"]; validatorVersion: string; validatedAt: string };
  promotion: { promotedBy: string; promotedAt: string; rationale: string };
};

export type ManifestVerification = {
  status: "intact" | "changed" | "incomplete";
  verifiedAt: string;
  findings: Array<{ severity: "error" | "warning"; path: string; message: string }>;
};

export type PromptTemplate = {
  id: string;
  label: string;
  path: string;
  formalism: "feature-model" | "generic-relation" | "core-metamodel" | "custom";
  description?: string;
};

export type PipelineRunInput = {
  run: RunRecord;
  bundle: BundleRecord;
  system?: SystemRecord;   // needed to auto-build the ARTEFACTS_REGISTRY
  systemFilesDir?: string;
  workspaceDir: string;
  promptPath: string;
  iterPromptPath?: string; // iterated-variant prompt for IS pipelines
  rootFeature?: string;
  domain?: string;
  onCandidateCompleted?: (completedCandidates: number) => void | Promise<void>;
};

export type PipelineRunResult = {
  output?: ModelOutput;
  outputPath?: string;
  cliCommand: string;
  exitCode: number;
  workspaceDir: string;
  candidateOutputPaths: string[];
  candidateOutputs: Array<{
    modelJson: Record<string, unknown>;
    llmProvider: string;
    llmModel: string;
  }>;
};
