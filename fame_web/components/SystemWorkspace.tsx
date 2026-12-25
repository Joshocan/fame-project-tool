"use client";

import { useCallback, useState } from "react";
import type { SystemRecord } from "@/lib/models";
import { CandidatesTable } from "@/components/CandidatesTable";
import { SystemManager } from "@/components/SystemManager";
import { TrustedModelsPanel } from "@/components/TrustedModelsPanel";
import { ShortlistPanel } from "@/components/ShortlistPanel";
import { InstanceSetsPanel } from "@/components/InstanceSetsPanel";

export function SystemWorkspace({ system }: { system: SystemRecord }) {
  const [tab, setTab] = useState<"artefacts" | "candidates" | "instances" | "trusted">("artefacts");
  const [selectedCandidateIds, setSelectedCandidateIds] = useState<string[]>([]);
  const [candidateRevision, setCandidateRevision] = useState(0);
  const candidatesChanged = useCallback(() => {
    setSelectedCandidateIds([]);
    setCandidateRevision((current) => current + 1);
  }, []);
  return (
    <div className="stack">
      <div className="row tabs">
        <button className={`tab ${tab === "artefacts" ? "active" : ""}`} type="button" onClick={() => setTab("artefacts")}>Artefacts</button>
        <button className={`tab ${tab === "candidates" ? "active" : ""}`} type="button" onClick={() => setTab("candidates")}>Candidates</button>
        <button className={`tab ${tab === "instances" ? "active" : ""}`} type="button" onClick={() => setTab("instances")}>Instance sets</button>
        <button className={`tab ${tab === "trusted" ? "active" : ""}`} type="button" onClick={() => setTab("trusted")}>Trusted models</button>
      </div>
      {tab === "artefacts" ? <SystemManager system={system} /> : tab === "candidates" ? <>
        <ShortlistPanel systemId={system.id} selectedCandidateIds={selectedCandidateIds} onApplied={candidatesChanged} />
        <CandidatesTable systemId={system.id} selectedIds={selectedCandidateIds} onSelectionChange={setSelectedCandidateIds} refreshToken={candidateRevision} onCandidatesChanged={candidatesChanged} />
      </> : tab === "instances" ? <InstanceSetsPanel systemId={system.id} /> : <TrustedModelsPanel systemId={system.id} />}
    </div>
  );
}
