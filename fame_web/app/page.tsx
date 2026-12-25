import Link from "next/link";

const workflowSteps = [
  "Create a system and upload the artefacts that describe it (PDFs, schemas, requirements, FHIR profiles, workflow docs).",
  "Pick a domain vocabulary so the extraction prompt knows which enum values apply to your domain.",
  "Configure a run — pick a pipeline preset and shortlisting strategy, then execute.",
  "Inspect the candidate models, promote one to Trusted with a rationale.",
];

export default function HomePage() {
  return (
    <div className="stack">
      <div className="panel stack">
        <p className="eyebrow">Artefact-driven model construction</p>
        <h2>FAME Web</h2>
        <p className="muted">
          Turn a bundle of software artefacts into a semantic system model.
          Then relate multiple system models to reason about interoperability.
        </p>
        <div className="row" style={{ marginTop: "0.25rem" }}>
          <Link href="/systems" className="button primary">
            Browse systems
          </Link>
        </div>
      </div>

      <div className="panel stack">
        <h3>Workflow</h3>
        <ol className="stepList">
          {workflowSteps.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      </div>
    </div>
  );
}
