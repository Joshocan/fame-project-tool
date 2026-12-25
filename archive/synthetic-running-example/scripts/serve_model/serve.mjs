#!/usr/bin/env node
// Local GraphQL server for the running example.
//
// Usage:
//   node serve.mjs                     # serves M1 (S1_gp) on :4000
//   node serve.mjs --system S1|S2|S3   # serves one system
//   node serve.mjs --system all        # merges M1+M2+M3 into one schema
//   node serve.mjs --port 4001         # custom port
//
// Loads the metamodel SDL (directives + core + FHIR extension), then
// the requested M*.graphql file(s), strips their placeholder Query,
// auto-generates a Query root with `<type>ById(id)` and `all<Type>s()`
// for every type marked `@dataConcept(kind: entity | document | ...)`,
// and resolves against the matching instances/*.sample.json bundle.

import { createYoga } from 'graphql-yoga';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse, print } from 'graphql';
import { makeExecutableSchema } from '@graphql-tools/schema';

const __dirname = dirname(fileURLToPath(import.meta.url));
const RE = join(__dirname, '..', '..');   // archive/synthetic-running-example/

// ---------- CLI ----------
const argv = process.argv.slice(2);
const args = new Map();
for (let i = 0; i < argv.length; i++) {
  const raw = argv[i];
  if (!raw.startsWith('--')) continue;
  const key = raw.slice(2);
  const next = argv[i + 1];
  if (next === undefined || next.startsWith('--')) {
    args.set(key, 'true');
  } else {
    args.set(key, next);
    i += 1;
  }
}
if (args.has('help')) {
  console.log(`Usage:
  node serve.mjs [--system S1|S2|S3|all] [--port 4000]

Examples:
  node serve.mjs --system S1
  node serve.mjs --system all --port 4001
`);
  process.exit(0);
}
const systemArg = (args.get('system') ?? 'S1').toUpperCase();
const port = Number(args.get('port') ?? 4000);

// ---------- System catalog ----------
const catalog = {
  S1: { modelFile: 'systems/S1_gp/model/M1.graphql',  instancesFile: 'instances/S1_gp.sample.json'  },
  S2: { modelFile: 'systems/S2_lab/model/M2.graphql', instancesFile: 'instances/S2_lab.sample.json' },
  S3: { modelFile: 'systems/S3_ehr/model/M3.graphql', instancesFile: 'instances/S3_ehr.sample.json' },
};

const targets = systemArg === 'ALL' ? ['S1', 'S2', 'S3'] : [systemArg];
for (const t of targets) {
  if (!catalog[t]) {
    console.error(`Unknown system: ${t}. Expected one of: S1, S2, S3, all.`);
    process.exit(1);
  }
}

const readRE = (rel) => readFileSync(join(RE, rel), 'utf8');

// ---------- Assemble SDL ----------
const metamodelSdl = [
  'metamodel/directives.graphql',
  'metamodel/core.graphql',
  'metamodel/extensions/fhir_hl7.graphql',
  'metamodel/extensions/fhir_norway.graphql',
].map(readRE).join('\n\n');

// Strip the placeholder `schema @systemModel(...) { query: Query }` block
// and the placeholder `type Query { _ping: String }` line from each per-system
// model file, so they can be merged and we can inject a generated Query root
// of our own. Regex-based stripping was too aggressive across excerpts that
// contain balanced punctuation; do it line-by-line with an explicit state.
const stripPlaceholders = (sdl) => {
  const out = [];
  let inSchemaBlock = false;
  for (const line of sdl.split('\n')) {
    if (inSchemaBlock) {
      if (/^\s*\}\s*$/.test(line)) inSchemaBlock = false;
      continue;
    }
    if (/^\s*schema(\s|@)/.test(line) && line.includes('{')) {
      // single-line schema declaration
      if (/\}\s*$/.test(line)) continue;
      inSchemaBlock = true;
      continue;
    }
    if (/^\s*type\s+Query\s*\{[^}]*\}\s*$/.test(line)) continue;
    out.push(line);
  }
  return out.join('\n');
};

const modelSdl = targets.map((t) => stripPlaceholders(readRE(catalog[t].modelFile))).join('\n\n');

// ---------- Walk AST to discover entity-like types ----------
const combinedNoQuery = metamodelSdl + '\n\n' + modelSdl;
let ast = parse(combinedNoQuery);

// Model files declare "marker" object types (e.g. relationships and
// constraints) as `type X @directive @directive` with no body. GraphQL
// requires every object type to declare ≥ 1 field, so inject a stub
// `_marker: Boolean` into any empty ObjectTypeDefinition.
const stubField = {
  kind: 'FieldDefinition',
  name: { kind: 'Name', value: '_marker' },
  arguments: [],
  type: { kind: 'NamedType', name: { kind: 'Name', value: 'Boolean' } },
  directives: [],
};

// Collect names of types declared in more than one system. When
// makeExecutableSchema merges duplicate type definitions, one wins
// unpredictably — and if the winner has a NonNull field on a value
// another system allows null for, all queries fail at runtime. Strip
// NonNull from fields on colliding types so the merged schema accepts
// any legal per-system instance ("loosest constraint wins").
const nameCounts = new Map();
for (const def of ast.definitions) {
  if (def.kind !== 'ObjectTypeDefinition') continue;
  nameCounts.set(def.name.value, (nameCounts.get(def.name.value) ?? 0) + 1);
}
const collidingNames = new Set([...nameCounts.entries()].filter(([, n]) => n > 1).map(([k]) => k));

const unwrapNonNull = (typeNode) =>
  typeNode.kind === 'NonNullType' ? unwrapNonNull(typeNode.type) : typeNode;

const patchedDefs = ast.definitions.map((def) => {
  if (def.kind !== 'ObjectTypeDefinition') return def;
  let fields = def.fields ?? [];
  if (fields.length === 0) fields = [stubField];
  if (collidingNames.has(def.name.value)) {
    fields = fields.map((f) => ({ ...f, type: unwrapNonNull(f.type) }));
  }
  return { ...def, fields };
});
ast = { ...ast, definitions: patchedDefs };

// Track which system(s) each @dataConcept type came from.
// The AST walks metamodel first (no dataConcept types there), then each
// per-system model in the order we loaded them.
const typeFirstSeenInSystem = new Map();  // typeName -> system letter
const typesPerSystem = new Map();          // system -> Set<typeName>
for (const t of targets) typesPerSystem.set(t, new Set());

// Since AST doesn't carry back the source system, re-parse each system's
// stripped SDL separately to attribute types. Pick up any type marked
// with @dataConcept OR @component — both should be queryable.
const isDomainDef = (def) =>
  def.kind === 'ObjectTypeDefinition' &&
  def.directives?.some((d) => d.name.value === 'dataConcept' || d.name.value === 'component');

for (const t of targets) {
  const perSystemAst = parse(stripPlaceholders(readRE(catalog[t].modelFile)));
  for (const def of perSystemAst.definitions) {
    if (!isDomainDef(def)) continue;
    typesPerSystem.get(t).add(def.name.value);
    if (!typeFirstSeenInSystem.has(def.name.value)) typeFirstSeenInSystem.set(def.name.value, t);
  }
}

// domainTypes preserves first-seen order, with metadata about whether the
// name collides across systems.
const domainTypes = [];   // { name, kind, systems: [t,...], colliding: boolean }
const seen = new Set();
for (const def of ast.definitions) {
  if (!isDomainDef(def)) continue;
  if (seen.has(def.name.value)) continue;
  seen.add(def.name.value);
  const marker =
    def.directives.find((d) => d.name.value === 'dataConcept') ||
    def.directives.find((d) => d.name.value === 'component');
  const kindArg = marker.arguments?.find((a) => a.name.value === 'kind');
  const kind = kindArg?.value.value ?? 'entity';
  const inSystems = targets.filter((t) => typesPerSystem.get(t).has(def.name.value));
  domainTypes.push({
    name: def.name.value,
    kind,
    systems: inSystems,
    colliding: inSystems.length > 1,
  });
}

if (domainTypes.length === 0) {
  console.error('No @dataConcept types found in the loaded models. Nothing to query.');
  process.exit(1);
}

const collisions = domainTypes.filter((t) => t.colliding);
if (collisions.length > 0) {
  console.warn(`  ! Types declared in multiple systems (per-system query fields will be generated):`);
  for (const t of collisions) console.warn(`      ${t.name}  (in ${t.systems.join(', ')})`);
}

// ---------- Generate Query root ----------
// For types that live in a single system, generate the standard
// `<lc>ById(id)` + `all<Type>s()` pair.
// For types that appear in multiple systems (e.g. Patient in M1 and M3),
// generate per-system fields (`s1Patients`, `s3Patients`, ...) so the
// runtime doesn't try to validate S3 rows against M1's stricter schema.
const lc = (s) => s.charAt(0).toLowerCase() + s.slice(1);
const queryFieldLines = [];
queryFieldLines.push('  # Auto-generated from every @dataConcept type in the loaded system model(s).');
for (const t of domainTypes) {
  if (t.colliding) {
    for (const sys of t.systems) {
      queryFieldLines.push(`  ${sys.toLowerCase()}${t.name}s: [${t.name}!]!`);
    }
    queryFieldLines.push(`  ${lc(t.name)}ById(id: ID!): ${t.name}`);
  } else {
    queryFieldLines.push(`  ${lc(t.name)}ById(id: ID!): ${t.name}`);
    queryFieldLines.push(`  all${t.name}s: [${t.name}!]!`);
  }
}
queryFieldLines.push('');
queryFieldLines.push('  # Meta helpers');
queryFieldLines.push('  systems: [String!]!');
queryFieldLines.push('  loadedTypes: [String!]!');
const querySdl = `type Query {\n${queryFieldLines.join('\n')}\n}`;

// Serialise the patched AST (with stub fields on empty marker types) then
// append the generated Query root.
const patchedSdl = print(ast);
const finalSdl = patchedSdl + '\n\n' + querySdl;

// ---------- Load instance data ----------
// Keep two indexes:
//   store[typeName]                     — union across ALL loaded systems (for non-colliding types + `<lc>ById`)
//   storeBySystem[system][typeName]     — per-system instance list (for colliding types)
const store = {};
const storeBySystem = {};
for (const t of targets) {
  storeBySystem[t] = {};
  const bundle = JSON.parse(readRE(catalog[t].instancesFile));
  for (const [typeName, arr] of Object.entries(bundle.instances)) {
    if (!store[typeName]) store[typeName] = [];
    store[typeName].push(...arr);
    storeBySystem[t][typeName] = arr;
  }
}

// ---------- Resolvers ----------
const Query = {};
for (const t of domainTypes) {
  // fetch-by-id searches the union of all instances of this type name.
  // For colliding types, `xById` still returns whichever id matches first.
  Query[`${lc(t.name)}ById`] = (_root, { id }) => (store[t.name] ?? []).find((x) => x.id === id) ?? null;

  if (t.colliding) {
    for (const sys of t.systems) {
      Query[`${sys.toLowerCase()}${t.name}s`] = () => storeBySystem[sys]?.[t.name] ?? [];
    }
  } else {
    Query[`all${t.name}s`] = () => store[t.name] ?? [];
  }
}
Query.systems = () => targets;
Query.loadedTypes = () => domainTypes.map((t) => t.name);

const resolvers = { Query };

// ---------- Build + serve ----------
let schema;
try {
  schema = makeExecutableSchema({ typeDefs: finalSdl, resolvers });
} catch (err) {
  console.error('Failed to build schema:');
  console.error(err.message ?? err);
  process.exit(1);
}

const yoga = createYoga({
  schema,
  graphiql: {
    title: `Running example — ${targets.join('+')}`,
    defaultQuery: `{
  systems
  loadedTypes
  ${targets.includes('S1') ? 'allPatients { id familyName givenName nhsNumber }' : ''}
}`.trim(),
  },
});

const server = createServer(yoga);
server.listen(port, () => {
  const totalInstances = Object.values(store).reduce((n, arr) => n + arr.length, 0);
  console.log('');
  console.log(`  Systems loaded : ${targets.join(', ')}`);
  console.log(`  Domain types   : ${domainTypes.map((t) => t.name).join(', ')}`);
  console.log(`  Instances      : ${totalInstances} across ${Object.keys(store).length} types`);
  console.log(`  GraphiQL       : http://localhost:${port}/graphql`);
  console.log('');
  console.log(`  curl example:`);
  console.log(`    curl -s -X POST localhost:${port}/graphql -H 'content-type: application/json' \\`);
  console.log(`         -d '{"query":"{ allPatients { id familyName nhsNumber } }"}' | jq`);
  console.log('');
});
