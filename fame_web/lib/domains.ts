export type Domain = {
  id: "healthcare" | "manufacturing";
  label: string;
  promptValue: string;
};

/** Domains are stable selection keys; vocabularies declare the key they support. */
export const domains: Domain[] = [
  {
    id: "healthcare",
    label: "Healthcare",
    promptValue: "Healthcare"
  },
  {
    id: "manufacturing",
    label: "Manufacturing",
    promptValue: "Manufacturing"
  }
];

export function getDomain(id: string | null | undefined): Domain | undefined {
  return domains.find((domain) => domain.id === id);
}

export function isDomainId(id: unknown): id is Domain["id"] {
  return typeof id === "string" && Boolean(getDomain(id));
}
