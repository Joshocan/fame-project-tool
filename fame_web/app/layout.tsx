import type { Metadata } from "next";
import { AppShell } from "@/components/AppShell";
import { listSystems } from "@/lib/storage";
import "./globals.css";

export const metadata: Metadata = {
  title: "FAME Web",
  description: "FAME — Framework for Artefact-Driven Modeling Environment: evidence-grounded system model construction and trust workflow."
};

export default async function RootLayout({
  children
}: Readonly<{ children: React.ReactNode }>) {
  const systems = await listSystems();

  return (
    <html lang="en">
      <body>
        <AppShell systems={systems}>{children}</AppShell>
      </body>
    </html>
  );
}
