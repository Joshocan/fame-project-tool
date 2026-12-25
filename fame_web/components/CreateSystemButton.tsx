"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import type { Route } from "next";
import { SystemRecord } from "@/lib/models";

export function CreateSystemButton() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);

  async function create() {
    setLoading(true);
    const res = await fetch("/api/systems", { method: "POST" });
    if (res.ok) {
      const system = (await res.json()) as SystemRecord;
      router.push(`/systems/${system.id}` as Route);
    } else {
      setLoading(false);
    }
  }

  return (
    <button className="button primary" onClick={create} disabled={loading}>
      {loading ? "Creating..." : "New system"}
    </button>
  );
}
