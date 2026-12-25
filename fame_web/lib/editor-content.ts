import path from "node:path";

export const MAX_EDITABLE_BYTES = 1_000_000;

const languageByExtension: Record<string, string> = {
  ".json": "json",
  ".yaml": "yaml",
  ".yml": "yaml",
  ".md": "markdown",
  ".markdown": "markdown",
  ".graphql": "graphql",
  ".gql": "graphql",
  ".ts": "typescript",
  ".tsx": "typescript",
  ".js": "javascript",
  ".jsx": "javascript",
  ".py": "python",
  ".csv": "plaintext",
  ".txt": "plaintext",
  ".xml": "xml",
  ".html": "html",
  ".css": "css",
};

export function editorLanguage(filename: string): string {
  return languageByExtension[path.extname(filename).toLowerCase()] ?? "plaintext";
}

export function isEditableText(filename: string, content: Buffer): boolean {
  if (content.byteLength > MAX_EDITABLE_BYTES || content.includes(0)) return false;
  return Boolean(languageByExtension[path.extname(filename).toLowerCase()]);
}
