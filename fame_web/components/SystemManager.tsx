"use client";

import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { Route } from "next";
import { SystemRecord, DomainVocabulary, SystemDeletionImpact } from "@/lib/models";
import { domains } from "@/lib/domains";
import { CodeEditor } from "@/components/CodeEditor";
import { artefactKinds, detectArtefactKind, detectLocatorHint, type ArtefactKind } from "@/lib/artefact-kind";

type Props = {
  system: SystemRecord;
};

type EditorState = {
  kind: "artefact" | "vocabulary";
  id: string;
  title: string;
  language: string;
  content: string;
  editable: boolean;
  message?: string;
  previewUrl?: string;
  vocabularySource?: "builtin" | "custom";
};

export function SystemManager({ system: initial }: Props) {
  const router = useRouter();
  const [system, setSystem] = useState(initial);
  const [editingName, setEditingName] = useState(false);
  const [nameInput, setNameInput] = useState(initial.name);
  const [selected, setSelected] = useState<string[]>(initial.files.map((f) => f.id));
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [archiving, setArchiving] = useState(false);
  const [showDelete, setShowDelete] = useState(false);
  const [deleteConfirmation, setDeleteConfirmation] = useState("");
  const [deleteImpact, setDeleteImpact] = useState<SystemDeletionImpact | null>(null);
  const [editor, setEditor] = useState<EditorState | null>(null);
  const [savingEditor, setSavingEditor] = useState(false);
  const [editorSize, setEditorSize] = useState({ width: 900, height: 520 });
  const [editorFullscreen, setEditorFullscreen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const editorPanelRef = useRef<HTMLDivElement>(null);
  const monacoEditorRef = useRef<{ layout: () => void } | null>(null);

  // Domain vocabulary picker
  const [vocabs, setVocabs] = useState<DomainVocabulary[]>([]);
  const [savingVocab, setSavingVocab] = useState(false);
  const [uploadingVocab, setUploadingVocab] = useState(false);
  const vocabFileRef = useRef<HTMLInputElement>(null);

  async function refreshVocabs() {
    try {
      const res = await fetch("/api/vocabularies");
      if (res.ok) setVocabs((await res.json()) as DomainVocabulary[]);
    } catch {
      /* leave list empty; user can retry */
    }
  }

  useEffect(() => {
    refreshVocabs();
  }, []);

  useEffect(() => {
    const syncFullscreenState = () => setEditorFullscreen(document.fullscreenElement === editorPanelRef.current);
    document.addEventListener("fullscreenchange", syncFullscreenState);
    return () => document.removeEventListener("fullscreenchange", syncFullscreenState);
  }, []);

  async function toggleEditorFullscreen() {
    const panel = editorPanelRef.current;
    if (!panel) return;
    if (document.fullscreenElement === panel) await document.exitFullscreen();
    else await panel.requestFullscreen();
  }

  function beginEditorResize(event: ReactPointerEvent<HTMLDivElement>) {
    event.preventDefault();
    const startX = event.clientX;
    const startY = event.clientY;
    const startSize = editorSize;
    const onMove = (moveEvent: PointerEvent) => {
      const width = Math.max(480, Math.min(window.innerWidth - 48, startSize.width + moveEvent.clientX - startX));
      const height = Math.max(280, Math.min(window.innerHeight - 80, startSize.height + moveEvent.clientY - startY));
      setEditorSize({ width, height });
      requestAnimationFrame(() => monacoEditorRef.current?.layout());
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp, { once: true });
  }

  async function changeVocabulary(vocabId: string | null) {
    setSavingVocab(true);
    setError("");
    try {
      const res = await fetch(`/api/systems/${system.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ vocabularyId: vocabId }),
      });
      if (res.ok) {
        const updated = (await res.json()) as SystemRecord;
        setSystem(updated);
      } else {
        const payload = await res.json().catch(() => ({ error: "Failed to update vocabulary." }));
        setError(payload.error ?? "Failed to update vocabulary.");
      }
    } finally {
      setSavingVocab(false);
    }
  }

  async function changeDomain(domainId: string) {
    setSavingVocab(true);
    setError("");
    try {
      const res = await fetch(`/api/systems/${system.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ domainId })
      });
      if (res.ok) {
        setSystem((await res.json()) as SystemRecord);
      } else {
        const payload = await res.json().catch(() => ({ error: "Failed to update domain." }));
        setError(payload.error ?? "Failed to update domain.");
      }
    } finally {
      setSavingVocab(false);
    }
  }

  async function uploadCustomVocabulary(file: File) {
    setUploadingVocab(true);
    setError("");
    try {
    const form = new FormData();
    form.append("file", file);
    form.append("domainId", system.domainId ?? "healthcare");
      const res = await fetch("/api/vocabularies", { method: "POST", body: form });
      if (!res.ok) {
        const payload = await res.json().catch(() => ({ error: "Upload failed." }));
        setError(payload.error ?? "Upload failed.");
        return;
      }
      const created = (await res.json()) as DomainVocabulary;
      await refreshVocabs();
      // auto-select the freshly uploaded vocab
      await changeVocabulary(created.id);
    } finally {
      setUploadingVocab(false);
      if (vocabFileRef.current) vocabFileRef.current.value = "";
    }
  }

  async function saveName() {
    const trimmed = nameInput.trim();
    if (!trimmed || trimmed === system.name) {
      setEditingName(false);
      setNameInput(system.name);
      return;
    }
    const res = await fetch(`/api/systems/${system.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: trimmed })
    });
    if (res.ok) {
      const updated = (await res.json()) as SystemRecord;
      setSystem(updated);
      setNameInput(updated.name);
    }
    setEditingName(false);
  }

  async function uploadFiles(files: FileList) {
    setUploading(true);
    setError("");
    const formData = new FormData();
    for (const file of files) formData.append("files", file);

    const res = await fetch(`/api/systems/${system.id}/files`, {
      method: "POST",
      body: formData
    });
    setUploading(false);

    if (!res.ok) {
      const payload = await res.json().catch(() => ({ error: "Upload failed." }));
      setError(payload.error ?? "Upload failed.");
      return;
    }

    const updated = (await res.json()) as SystemRecord;
    setSystem(updated);
    setSelected(updated.files.map((f) => f.id));
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  async function deleteFile(fileId: string) {
    const res = await fetch(`/api/systems/${system.id}/files/${fileId}`, {
      method: "DELETE"
    });
    if (res.ok) {
      const updated = (await res.json()) as SystemRecord;
      setSystem(updated);
      setSelected((s) => s.filter((id) => id !== fileId));
    }
  }

  async function changeArtefactKind(fileId: string, kindOverride: ArtefactKind | null) {
    setError("");
    const res = await fetch(`/api/systems/${system.id}/files/${fileId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kindOverride })
    });
    const payload = await res.json().catch(() => ({ error: "Unable to update artefact kind." }));
    if (!res.ok) { setError(payload.error ?? "Unable to update artefact kind."); return; }
    setSystem(payload as SystemRecord);
  }

  async function openArtefactEditor(file: SystemRecord["files"][number]) {
    setError("");
    const res = await fetch(`/api/systems/${system.id}/files/${file.id}/content`, { cache: "no-store" });
    const payload = await res.json().catch(() => ({ error: "Unable to load artefact." })) as {
      error?: string;
      content?: string;
      language?: string;
      editable?: boolean;
      message?: string;
      previewUrl?: string;
    };
    if (!res.ok) {
      setError(payload.error ?? "Unable to load artefact.");
      return;
    }
    setEditor({
      kind: "artefact",
      id: file.id,
      title: file.filename,
      language: payload.language ?? "plaintext",
      content: payload.content ?? "",
      editable: Boolean(payload.editable),
      message: payload.message,
      previewUrl: payload.previewUrl
    });
  }

  async function openVocabularyEditor(vocabularyId: string) {
    setError("");
    const res = await fetch(`/api/vocabularies/${vocabularyId}/content`, { cache: "no-store" });
    const payload = await res.json().catch(() => ({ error: "Unable to load vocabulary." })) as {
      error?: string;
      yamlText?: string;
      language?: string;
      editable?: boolean;
      vocabulary?: DomainVocabulary;
    };
    if (!res.ok || !payload.vocabulary) {
      setError(payload.error ?? "Unable to load vocabulary.");
      return;
    }
    setEditor({
      kind: "vocabulary",
      id: vocabularyId,
      title: payload.vocabulary.displayName,
      language: payload.language ?? "yaml",
      content: payload.yamlText ?? "",
      editable: Boolean(payload.editable),
      vocabularySource: payload.vocabulary.source,
      message: payload.editable ? undefined : "Built-in vocabularies are read-only. Create a custom copy to edit."
    });
  }

  async function saveEditor() {
    if (!editor || !editor.editable) return;
    setSavingEditor(true);
    setError("");
    try {
      const url = editor.kind === "artefact"
        ? `/api/systems/${system.id}/files/${editor.id}/content`
        : `/api/vocabularies/${editor.id}/content`;
      const body = editor.kind === "artefact" ? { content: editor.content } : { yamlText: editor.content };
      const res = await fetch(url, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      const payload = await res.json().catch(() => ({ error: "Unable to save changes." }));
      if (!res.ok) {
        setError(payload.error ?? "Unable to save changes.");
        return;
      }
      if (editor.kind === "artefact") setSystem(payload as SystemRecord);
      else await refreshVocabs();
      setEditor(null);
    } finally {
      setSavingEditor(false);
    }
  }

  async function cloneVocabulary(vocabularyId: string) {
    setSavingEditor(true);
    setError("");
    try {
      const res = await fetch(`/api/vocabularies/${vocabularyId}/clone`, { method: "POST" });
      const payload = await res.json().catch(() => ({ error: "Unable to create editable copy." }));
      if (!res.ok) {
        setError(payload.error ?? "Unable to create editable copy.");
        return;
      }
      const copy = payload as DomainVocabulary;
      await refreshVocabs();
      await changeVocabulary(copy.id);
      await openVocabularyEditor(copy.id);
    } finally {
      setSavingEditor(false);
    }
  }

  async function setArchived(archived: boolean) {
    setArchiving(true);
    setError("");
    try {
      const res = await fetch(`/api/systems/${system.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ archived })
      });
      const payload = await res.json().catch(() => ({ error: "Unable to update system." }));
      if (!res.ok) {
        setError(payload.error ?? "Unable to update system.");
        return;
      }
      const updated = payload as SystemRecord;
      setSystem(updated);
      if (archived) router.push("/systems?archived=1" as Route);
      else router.push("/systems" as Route);
    } finally {
      setArchiving(false);
    }
  }

  async function openDelete() {
    setShowDelete(true);
    setDeleteConfirmation("");
    setDeleteImpact(null);
    setError("");
    const res = await fetch(`/api/systems/${system.id}?impact=1`, { cache: "no-store" });
    if (!res.ok) {
      setError("Unable to load deletion impact.");
      return;
    }
    const payload = await res.json() as { impact: SystemDeletionImpact };
    setDeleteImpact(payload.impact);
  }

  async function permanentlyDelete() {
    setSubmitting(true);
    setError("");
    try {
      const res = await fetch(`/api/systems/${system.id}`, {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmation: deleteConfirmation })
      });
      const payload = await res.json().catch(() => ({ error: "Unable to permanently delete system." }));
      if (!res.ok) {
        setError(payload.error ?? "Unable to permanently delete system.");
        return;
      }
      router.push("/systems?archived=1" as Route);
    } finally {
      setSubmitting(false);
    }
  }

  function toggle(fileId: string) {
    setSelected((s) =>
      s.includes(fileId) ? s.filter((id) => id !== fileId) : [...s, fileId]
    );
  }

  function toggleAll(checked: boolean) {
    setSelected(checked ? system.files.map((f) => f.id) : []);
  }

  async function proceed() {
    if (selected.length === 0) {
      setError("Select at least one artefact to continue.");
      return;
    }
    setSubmitting(true);
    setError("");

    const res = await fetch("/api/bundles", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repoKey: system.name,
        commitSha: `system-${system.id}`,
        selectedArtefactPaths: selected,
        sourceType: "system",
        sourceId: system.id
      })
    });

    setSubmitting(false);
    if (!res.ok) {
      setError("Failed to create bundle.");
      return;
    }

    const { id } = (await res.json()) as { id: string };
    router.push(`/runs/new?bundleId=${id}` as Route);
  }

  const allSelected =
    system.files.length > 0 && selected.length === system.files.length;
  const selectedDomainId = system.domainId ?? "healthcare";
  const compatibleVocabs = vocabs.filter((vocab) => vocab.domainId === selectedDomainId);
  const selectedVocabulary = compatibleVocabs.find((vocab) => vocab.id === system.vocabularyId);

  if (system.archivedAt) {
    return (
      <div className="stack">
        <div className="panel stack">
          <p className="eyebrow">Archived system</p>
          <h2>{system.name}</h2>
          <p className="muted">Archived {new Date(system.archivedAt).toLocaleString()}. Its artefacts and run history are retained, but it cannot be used to create new runs.</p>
          <div className="row" style={{ gap: "0.5rem", flexWrap: "wrap" }}>
            <button className="button primary" type="button" disabled={archiving} onClick={() => void setArchived(false)}>
              {archiving ? "Restoring…" : "Restore system"}
            </button>
            <button className="button ghost" type="button" style={{ color: "var(--error)" }} onClick={() => void openDelete()}>
              Delete permanently…
            </button>
          </div>
        </div>

        {showDelete ? (
          <div className="panel stack">
            <h3>Permanently delete {system.name}</h3>
            <p className="error">This cannot be undone. It removes the system, its uploaded artefacts, associated bundles, runs, and local run workspaces.</p>
            {deleteImpact ? (
              <ul className="list">
                <li>{deleteImpact.artefactCount} artefact(s)</li>
                <li>{deleteImpact.bundleCount} bundle(s)</li>
                <li>{deleteImpact.runCount} run(s)</li>
                <li>{deleteImpact.candidateCount} candidate record(s)</li>
                <li>{deleteImpact.trustedModelCount} trusted model(s)</li>
              </ul>
            ) : <p className="muted">Calculating deletion impact…</p>}
            <label className="label" htmlFor="delete-confirmation">
              Type <code>{`DELETE ${system.name}`}</code> to confirm
            </label>
            <input
              id="delete-confirmation"
              className="input"
              value={deleteConfirmation}
              onChange={(event) => setDeleteConfirmation(event.target.value)}
              autoComplete="off"
            />
            <div className="row" style={{ gap: "0.5rem" }}>
              <button
                className="button"
                type="button"
                style={{ color: "var(--error)" }}
                disabled={submitting || deleteConfirmation !== `DELETE ${system.name}`}
                onClick={() => void permanentlyDelete()}
              >
                {submitting ? "Deleting…" : "Delete permanently"}
              </button>
              <button className="button ghost" type="button" onClick={() => setShowDelete(false)}>Cancel</button>
            </div>
          </div>
        ) : null}
        {error ? <p className="error">{error}</p> : null}
      </div>
    );
  }

  return (
    <div className="stack">
      {/* Name */}
      <div className="panel stack">
        {editingName ? (
          <div className="row" style={{ gap: "0.5rem" }}>
            <input
              className="input"
              value={nameInput}
              onChange={(e) => setNameInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") saveName();
                if (e.key === "Escape") {
                  setEditingName(false);
                  setNameInput(system.name);
                }
              }}
              autoFocus
            />
            <button className="button primary" onClick={saveName}>Save</button>
            <button
              className="button"
              onClick={() => {
                setEditingName(false);
                setNameInput(system.name);
              }}
            >
              Cancel
            </button>
          </div>
        ) : (
          <div className="row spaceBetween">
            <h2>{system.name}</h2>
            <div className="row" style={{ gap: "0.5rem" }}>
              <button className="button ghost" onClick={() => setEditingName(true)}>Rename</button>
              <button className="button ghost" disabled={archiving} onClick={() => void setArchived(true)}>Archive system</button>
            </div>
          </div>
        )}
        <p className="muted">
          Created {new Date(system.createdAt).toLocaleString()} &middot;{" "}
          {system.files.length} file{system.files.length !== 1 ? "s" : ""}
        </p>
      </div>

      {/* Domain and vocabulary */}
      <div className="panel stack">
        <div className="row spaceBetween">
          <h3>Domain and vocabulary</h3>
          <span className="muted" style={{ fontSize: "0.78rem" }}>
            populates the extensible enums the pipeline prompt uses
          </span>
        </div>
        <label className="label" htmlFor="domain-select">Domain</label>
        <select
          id="domain-select"
          className="input"
          style={{ maxWidth: "26rem" }}
          value={selectedDomainId}
          disabled={savingVocab || uploadingVocab}
          onChange={(event) => void changeDomain(event.target.value)}
        >
          {domains.map((domain) => <option key={domain.id} value={domain.id}>{domain.label}</option>)}
        </select>
        <label className="label" htmlFor="vocabulary-select">Vocabulary</label>
        <div className="row" style={{ gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
          <select
            id="vocabulary-select"
            className="input"
            style={{ maxWidth: "26rem" }}
            value={system.vocabularyId ?? ""}
            disabled={savingVocab || uploadingVocab}
            onChange={(e) => changeVocabulary(e.target.value || null)}
          >
            <option value="">None (metamodel base enums only)</option>
            {compatibleVocabs.some((v) => v.source === "builtin") && (
              <optgroup label="Built-in">
                {compatibleVocabs
                  .filter((v) => v.source === "builtin")
                  .map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.displayName}
                    </option>
                  ))}
              </optgroup>
            )}
            {compatibleVocabs.some((v) => v.source === "custom") && (
              <optgroup label="Custom">
                {compatibleVocabs
                  .filter((v) => v.source === "custom")
                  .map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.displayName}
                    </option>
                  ))}
              </optgroup>
            )}
          </select>

          <input
            ref={vocabFileRef}
            type="file"
            accept=".yaml,.yml"
            className="input"
            style={{ maxWidth: "16rem" }}
            disabled={uploadingVocab}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) uploadCustomVocabulary(f);
            }}
          />
          {(savingVocab || uploadingVocab) && (
            <span className="muted">{uploadingVocab ? "Uploading…" : "Saving…"}</span>
          )}
        </div>
        {system.vocabularyId ? (
          <p className="muted" style={{ fontSize: "0.78rem" }}>
            Selected: <strong>{system.vocabularyId}</strong> — the pipeline will pass
            this vocabulary as <code>{"{{DOMAIN_VOCABULARY}}"}</code> to the LLM prompt.
          </p>
        ) : (
          <p className="muted" style={{ fontSize: "0.78rem" }}>
            {compatibleVocabs.length === 0
              ? "No vocabulary is available for this domain yet. Upload one or use the base metamodel enums."
              : "None selected — the LLM will get only the base metamodel enums."}
          </p>
        )}
        {selectedVocabulary ? (
          <div className="row" style={{ gap: "0.5rem" }}>
            <button className="button ghost" type="button" onClick={() => void openVocabularyEditor(selectedVocabulary.id)}>
              {selectedVocabulary.source === "builtin" ? "View vocabulary" : "View / edit vocabulary"}
            </button>
          </div>
        ) : null}
      </div>

      {/* Upload */}
      <div className="panel stack">
        <h3>Upload artefacts</h3>
        <p className="muted">
          Add PDF, text, markdown, or other artefact files. Multiple files can be
          selected at once.
        </p>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          className="input"
          onChange={(e) => {
            if (e.target.files?.length) uploadFiles(e.target.files);
          }}
        />
        {uploading && <p className="muted">Uploading...</p>}
      </div>

      {/* File list */}
      <div className="panel stack">
        <div className="row spaceBetween">
          <h3>Artefacts in this system</h3>
          <span className="badge">{selected.length} / {system.files.length} selected</span>
        </div>

        {system.files.length === 0 ? (
          <p className="muted">No artefacts yet — upload files above.</p>
        ) : (
          <>
            <label className="row" style={{ gap: "0.45rem" }}>
              <input
                type="checkbox"
                checked={allSelected}
                onChange={(e) => toggleAll(e.currentTarget.checked)}
              />
              <span>Select / deselect all</span>
            </label>

            <div className="stack" style={{ gap: "0.5rem", marginTop: "0.25rem" }}>
              {system.files.map((file) => (
                <div
                  key={file.id}
                  className="artefactRow row spaceBetween"
                  style={{ cursor: "default" }}
                >
                  <div
                    className="row"
                    style={{ gap: "0.6rem", flex: 1 }}
                  >
                    <input
                      type="checkbox"
                      aria-label={`Select ${file.filename}`}
                      checked={selected.includes(file.id)}
                      onChange={() => toggle(file.id)}
                    />
                    <div>
                      <strong className="artefactPath">{file.filename}</strong>
                      <p className="muted artefactMeta">
                        {(file.size / 1024).toFixed(1)} KB &middot;{" "}
                        {new Date(file.uploadedAt).toLocaleString()}
                      </p>
                      <div className="artefactKindControl">
                        <span className="muted">Detected: <strong>{detectArtefactKind(file.filename)}</strong> · Locator: <strong>{detectLocatorHint(file.filename)}</strong></span>
                        <label>
                          <span className="srOnly">Override artefact kind for {file.filename}</span>
                          <select className="input" value={file.kindOverride ?? ""} onChange={(event) => void changeArtefactKind(file.id, event.target.value ? event.target.value as ArtefactKind : null)}>
                            <option value="">Use detected kind ({detectArtefactKind(file.filename)})</option>
                            {artefactKinds.map((kind) => <option key={kind} value={kind}>{kind}</option>)}
                          </select>
                        </label>
                        {file.kindOverride ? <span className="artefactEffectiveKind">Effective: {file.kindOverride} · applies to future runs</span> : null}
                      </div>
                    </div>
                  </div>
                  <button
                    className="button ghost"
                    style={{ flexShrink: 0 }}
                    onClick={() => void openArtefactEditor(file)}
                    title="View or edit artefact"
                  >
                    View / Edit
                  </button>
                  <button
                    className="button ghost"
                    style={{ color: "var(--error)", flexShrink: 0 }}
                    onClick={() => deleteFile(file.id)}
                    title="Remove artefact"
                  >
                    Remove
                  </button>
                </div>
              ))}
            </div>
          </>
        )}
      </div>

      <div className="row spaceBetween" style={{ alignItems: "center" }}>
        <Link href="/systems" className="button secondary">Systems</Link>
        <button
          type="button"
          className="button primary"
          onClick={proceed}
          disabled={submitting || selected.length === 0}
        >
          {submitting ? "Creating bundle..." : "Continue to pipeline selection"}
        </button>
      </div>
      {editor ? (
        <div ref={editorPanelRef} className="panel stack editorFullscreen">
          <div className="row spaceBetween">
            <div>
              <p className="eyebrow">{editor.kind === "artefact" ? "Artefact editor" : "Vocabulary editor"}</p>
              <h3>{editor.title}</h3>
            </div>
            <div className="row" style={{ gap: "0.5rem" }}>
              <button className="button ghost" type="button" onClick={() => void toggleEditorFullscreen()}>
                {editorFullscreen ? "Exit full screen" : "Full screen"}
              </button>
              <button className="button ghost" type="button" onClick={() => { if (document.fullscreenElement === editorPanelRef.current) void document.exitFullscreen(); setEditor(null); }}>Close</button>
            </div>
          </div>
          {editor.message ? <p className="muted">{editor.message}</p> : null}
          <div
            className="resizableEditor"
            style={{
              width: editorFullscreen ? "100%" : `${editorSize.width}px`,
              height: editorFullscreen ? "calc(100vh - 12rem)" : `${editorSize.height}px`
            }}
          >
            {editor.previewUrl ? (
              <iframe title={`${editor.title} preview`} src={editor.previewUrl} />
            ) : editor.content || editor.editable ? (
              <CodeEditor
                value={editor.content}
                language={editor.language}
                height="100%"
                readOnly={!editor.editable}
                onChange={(content) => setEditor((current) => current ? { ...current, content } : current)}
                onMount={(mountedEditor) => { monacoEditorRef.current = mountedEditor; }}
              />
            ) : <p className="muted">Preview is unavailable for this file type.</p>}
            {!editorFullscreen ? (
              <div
                className="editorResizeHandle"
                role="presentation"
                onPointerDown={beginEditorResize}
                title="Drag to resize editor"
              />
            ) : null}
          </div>
          <div className="row" style={{ gap: "0.5rem" }}>
            {editor.editable ? (
              <button className="button primary" type="button" disabled={savingEditor} onClick={() => void saveEditor()}>
                {savingEditor ? "Saving…" : "Save changes"}
              </button>
            ) : null}
            {editor.kind === "vocabulary" && editor.vocabularySource === "builtin" ? (
              <button className="button" type="button" disabled={savingEditor} onClick={() => void cloneVocabulary(editor.id)}>
                {savingEditor ? "Creating copy…" : "Create editable copy"}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}
      {error && <p className="error">{error}</p>}
    </div>
  );
}
