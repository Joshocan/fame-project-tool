import { notFound } from "next/navigation";
import { getSystem } from "@/lib/storage";
import { SystemWorkspace } from "@/components/SystemWorkspace";

export default async function SystemPage({
  params
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const system = await getSystem(id);
  if (!system) notFound();

  return (
    <div className="stack">
      <section className="panel">
        <p className="eyebrow">Step 2 · Artefact curation — System</p>
      </section>
      <SystemWorkspace system={system} />
    </div>
  );
}
