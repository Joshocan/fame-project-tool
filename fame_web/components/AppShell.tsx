"use client";

import Link from "next/link";
import type { Route } from "next";
import { usePathname } from "next/navigation";
import { PropsWithChildren } from "react";
import { SystemRecord } from "@/lib/models";
import { HealthStatusIndicator } from "./HealthStatusIndicator";

type AppShellProps = PropsWithChildren<{
  systems: SystemRecord[];
}>;

const navItems: { href: Route; label: string; exact: boolean }[] = [
  { href: "/", label: "Overview", exact: true },
  { href: "/systems", label: "Systems", exact: false },
  { href: "/diagnostics", label: "Diagnostics", exact: false },
];

export function AppShell({ children, systems }: AppShellProps) {
  const pathname = usePathname();

  return (
    <div className="shell">
      <header className="topBar">
        <div className="topBarBrand">
          <span className="topBarEyebrow">FAME</span>
          <span className="topBarTitle">Web</span>
        </div>
        <div className="topBarDivider" />
        <nav className="topBarNav">
          {navItems.map(({ href, label, exact }) => {
            const active = exact ? pathname === href : pathname.startsWith(href);
            return (
              <Link key={href} href={href} className={`topNavLink${active ? " active" : ""}`}>
                {label}
              </Link>
            );
          })}
        </nav>
        <div style={{ marginLeft: "auto" }}>
          <HealthStatusIndicator />
        </div>
      </header>

      <div className="contentArea">
        <aside className="sourcesPanel">
          <div className="panelHeader">
            <span className="panelTitle">Systems</span>
          </div>
          <div className="panelBody stack sourcesListWrap">
            <Link href="/systems" className="button ghost">
              New system
            </Link>
            {systems.length ? (
              <div className="stack sourceList">
                {systems.map((c) => (
                  <Link key={c.id} href={`/systems/${c.id}` as Route} className="sourceCard">
                    <strong>{c.name}</strong>
                    <span className="muted">
                      {c.files.length} file{c.files.length !== 1 ? "s" : ""}
                    </span>
                  </Link>
                ))}
              </div>
            ) : (
              <p className="muted">No systems yet.</p>
            )}
          </div>
        </aside>

        <main className="mainPanel">{children}</main>
      </div>
    </div>
  );
}
