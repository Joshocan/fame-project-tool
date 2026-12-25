import Link from "next/link";
import type { Route } from "next";
import { listSystems } from "@/lib/storage";
import { CreateSystemButton } from "@/components/CreateSystemButton";

export default async function SystemsPage({
  searchParams
}: {
  searchParams: Promise<{ archived?: string }>;
}) {
  const { archived } = await searchParams;
  const showArchived = archived === "1";
  const systems = await listSystems({ includeArchived: showArchived });
  const visibleSystems = showArchived ? systems.filter((system) => system.archivedAt) : systems;

  return (
    <div className="stack">
      <div className="panel stack">
        <div className="row spaceBetween">
          <div>
            <p className="eyebrow">Step 1 · Systems</p>
            <h2>Artefact systems</h2>
            <p className="muted">
              Each system holds a set of uploaded artefacts for a FAME
              experiment. Create a system, upload your files, then proceed to
              pipeline selection.
            </p>
          </div>
          <div className="row" style={{ gap: "0.5rem" }}>
            <Link className="button ghost" href={showArchived ? "/systems" : "/systems?archived=1"}>
              {showArchived ? "Active systems" : "Archived systems"}
            </Link>
            {!showArchived ? <CreateSystemButton /> : null}
          </div>
        </div>
      </div>

      {visibleSystems.length === 0 ? (
        <div className="panel stack">
          <p className="muted">No {showArchived ? "archived" : "active"} systems yet.</p>
          {!showArchived ? <CreateSystemButton /> : null}
        </div>
      ) : (
        <div className="grid">
          {visibleSystems.map((system) => (
            <Link
              key={system.id}
              href={`/systems/${system.id}` as Route}
              className="card selectable stack"
            >
              <strong>{system.name}</strong>
              <p className="muted">
                {system.files.length} file
                {system.files.length !== 1 ? "s" : ""}
              </p>
              <p className="muted" style={{ fontSize: "0.78rem" }}>
                {showArchived && system.archivedAt
                  ? `Archived ${new Date(system.archivedAt).toLocaleString()}`
                  : `Created ${new Date(system.createdAt).toLocaleString()}`}
              </p>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
