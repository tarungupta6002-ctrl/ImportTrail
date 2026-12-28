/**
 * Canonical ranking normalization, concept equivalents, path classifiers, and
 * role multipliers mirrored from ``src/importtrail/rag/ranking_rules.json``.
 *
 * Parity is enforced by both ``tests/test_ranking_parity.py`` and
 * ``frontend/src/ml/rankingParity.test.ts`` so Docker frontend builds remain
 * self-contained without drifting from backend retrieval rules.
 */

export const STOP_WORDS = new Set([
  'a', 'about', 'across', 'an', 'and', 'app', 'application', 'are', 'as', 'at',
  'be', 'been', 'being', 'by', 'can', 'code', 'codebase', 'could', 'did', 'do',
  'does', 'done', 'during', 'execute', 'executed', 'executes', 'execution',
  'file', 'files', 'find', 'for', 'from', 'get', 'got', 'had', 'has', 'have',
  'how', 'if', 'implemented', 'in', 'into', 'is', 'it', 'its', 'make', 'makes',
  'me', 'mechanism', 'module', 'modules', 'not', 'of', 'on', 'or', 'our',
  'overview', 'perform', 'performed', 'performs', 'repo', 'repository', 'should',
  'show', 'so', 'tell', 'that', 'the', 'these', 'this', 'those', 'to', 'up',
  'us', 'used', 'using', 'was', 'we', 'were', 'what', 'when', 'where', 'which',
  'who', 'why', 'will', 'with', 'work', 'works', 'would', 'you', 'your',
]);

export const CONCEPT_EQUIVALENTS: Readonly<Record<string, readonly string[]>> = {
  auth: ['authentication', 'authenticate', 'authenticated'],
  authenticate: ['auth', 'authentication', 'authenticated'],
  authenticated: ['auth', 'authentication', 'authenticate'],
  authentication: ['auth', 'authenticate', 'authenticated'],
  authorization: ['auth', 'authorize', 'authorized', 'authz'],
  authorize: ['authorization', 'authorized', 'authz'],
  authz: ['authorization', 'authorize'],
  cache: ['caching', 'cached'],
  cached: ['cache', 'caching'],
  caching: ['cache', 'cached'],
  config: ['configuration', 'configure', 'configured'],
  configure: ['config', 'configuration', 'configured'],
  configuration: ['config', 'configure', 'configured'],
  deserialize: ['deserialization', 'deserialized', 'deserializer'],
  deserialization: ['deserialize', 'deserialized', 'deserializer'],
  describe: ['described', 'describing', 'description'],
  described: ['describe', 'describing', 'description'],
  describing: ['describe', 'described', 'description'],
  description: ['describe', 'described', 'describing'],
  evict: ['evicted', 'evicting', 'eviction'],
  evicted: ['evict', 'evicting', 'eviction'],
  evicting: ['evict', 'evicted', 'eviction'],
  eviction: ['evict', 'evicted', 'evicting'],
  generate: ['generated', 'generating', 'generation', 'generator'],
  generated: ['generate', 'generating', 'generation', 'generator'],
  generating: ['generate', 'generated', 'generation', 'generator'],
  generation: ['generate', 'generated', 'generating', 'generator'],
  generator: ['generate', 'generated', 'generating', 'generation'],
  handle: ['handler', 'handlers', 'handling'],
  handler: ['handle', 'handling', 'handlers'],
  handling: ['handle', 'handler', 'handlers'],
  init: ['initialize', 'initialization', 'initialized'],
  initialization: ['init', 'initialize', 'initialized'],
  initialize: ['init', 'initialization', 'initialized'],
  manage: ['managed', 'management', 'manager'],
  managed: ['manage', 'management', 'manager'],
  management: ['manage', 'managed', 'manager'],
  manager: ['manage', 'managed', 'management'],
  normalization: ['normalize', 'normalized', 'normalizer'],
  normalize: ['normalization', 'normalized', 'normalizer'],
  optimization: ['optimize', 'optimized', 'optimizer'],
  optimize: ['optimization', 'optimized', 'optimizer'],
  parse: ['parser', 'parsed', 'parsing'],
  parser: ['parse', 'parsing', 'parsed'],
  parsing: ['parse', 'parser', 'parsed'],
  persist: ['persisted', 'persistent', 'persistence'],
  persisted: ['persist', 'persistent', 'persistence'],
  persistence: ['persist', 'persisted', 'persistent'],
  persistent: ['persist', 'persisted', 'persistence'],
  process: ['processed', 'processing', 'processor'],
  processed: ['process', 'processing', 'processor'],
  processing: ['process', 'processed', 'processor'],
  processor: ['process', 'processed', 'processing'],
  register: ['registered', 'registration', 'registry'],
  registered: ['register', 'registration', 'registry'],
  registration: ['register', 'registered', 'registry'],
  registry: ['register', 'registered', 'registration'],
  route: ['router', 'routes', 'routing'],
  router: ['route', 'routes', 'routing'],
  routing: ['route', 'router', 'routes'],
  serialization: ['serialize', 'serialized', 'serializer'],
  serialize: ['serialization', 'serialized', 'serializer'],
  stringify: ['stringified', 'stringifying', 'stringification'],
  stringified: ['stringify', 'stringifying', 'stringification'],
  stringifying: ['stringify', 'stringified', 'stringification'],
  stringification: ['stringify', 'stringified', 'stringifying'],
  tokenization: ['tokenize', 'tokenized', 'tokenizer'],
  tokenize: ['tokenization', 'tokenized', 'tokenizer'],
  valid: ['validate', 'validated', 'validation', 'validator'],
  validate: ['valid', 'validation', 'validated', 'validator'],
  validation: ['valid', 'validate', 'validated', 'validator'],
  validator: ['valid', 'validate', 'validation'],
};

export const TEST_INTENT_WORDS = new Set([
  'assert', 'fixture', 'fixtures', 'jest', 'mock', 'mocks',
  'pytest', 'spec', 'specs', 'testing', 'tests', 'vitest',
]);
export const SCRIPT_INTENT_WORDS = new Set([
  'args', 'argument', 'arguments', 'argv', 'cli', 'command', 'commands',
  'entrypoint', 'flag', 'flags', 'migrate', 'migration', 'script',
  'scripts', 'seed', 'seeding',
]);
export const CLASS_INTENT_WORDS = new Set([
  'class', 'classes', 'constructor', 'extends', 'fields', 'hierarchy',
  'implements', 'inheritance', 'overview', 'properties',
]);
export const TYPE_INTENT_WORDS = new Set([
  'declaration', 'declarations', 'dts', 'interface', 'interfaces',
  'overload', 'signature', 'signatures', 'type', 'types', 'typing', 'typings',
]);
export const ROUTE_INTENT_WORDS = new Set([
  'api', 'controller', 'controllers', 'endpoint', 'endpoints', 'http',
  'middleware', 'request', 'requests', 'response', 'route', 'routes', 'webhook',
]);
export const UI_INTENT_WORDS = new Set([
  'banner', 'button', 'card', 'component', 'components', 'dialog',
  'drawer', 'footer', 'header', 'modal', 'page', 'panel',
]);
export const NON_PROD_INTENT_WORDS = new Set([
  'bench', 'benchmark', 'benchmarks', 'demo', 'demos', 'doc', 'docs',
  'documentation', 'example', 'examples', 'guide', 'perf', 'performance',
  'readme', 'sample', 'samples',
]);

export const TEST_PATH_SUBSTRINGS = ['.test.', '.spec.', '.test-d.'] as const;
export const TEST_PATH_DIRS = ['test', 'tests', '__tests__', 'test-d'] as const;
export const TYPE_ONLY_EXTENSIONS = ['.d.ts', '.d.mts', '.d.cts'] as const;
export const TYPE_ONLY_BASENAMES = ['types.ts', 'types.tsx', 'interfaces.ts'] as const;
export const TYPE_PATH_DIRS = ['types', 'typings'] as const;
export const NON_PROD_DIRS = [
  'bench', 'benchmark', 'benchmarks', '__performance_tests__',
  'demo', 'demos', 'doc', 'docs', 'example', 'examples', 'samples',
] as const;
export const HTTP_ROUTE_BASENAMES = ['route.ts', 'route.tsx', 'route.js', 'route.jsx', 'route.mjs'] as const;
export const HTTP_ROUTE_DIRS = ['app/api', 'pages/api', 'controllers', 'routes'] as const;
export const CORE_LIB_DIRS = ['lib', 'core', 'utils', 'graph', 'ml', 'rag'] as const;

export const ROLE_MULTIPLIERS = {
  test_unrequested: 0.60,
  test_requested: 1.30,
  non_test_when_test_requested: 0.82,
  type_unrequested: 0.55,
  type_requested: 1.30,
  non_type_when_type_requested: 0.85,
  non_prod_unrequested: 0.45,
  script_unrequested: 0.66,
  cli_requested: 1.12,
  http_route_broad: 0.80,
  http_route_requested: 1.08,
  core_lib: 1.16,
} as const;

export function stemToken(word: string): string {
  if (word.length <= 3) return word;
  if ((word.endsWith('ization') || word.endsWith('isation')) && word.length > 8) return word.slice(0, -5);
  if (word.endsWith('ation') && word.length > 6) return word.slice(0, -3);
  if ((word.endsWith('ition') || word.endsWith('ution') || word.endsWith('etion')) && word.length > 6) {
    return word.slice(0, -3);
  }
  if (word.endsWith('tion') && word.length > 6 && !'aiu'.includes(word[word.length - 5])) {
    return word.slice(0, -3);
  }
  if (word.endsWith('ies') && word.length > 4) return `${word.slice(0, -3)}y`;
  if (word.endsWith('izer') && word.length > 5) return word.slice(0, -2);
  if (word.endsWith('ator') && word.length > 5) return word.slice(0, -2);
  if (word.endsWith('ing') && word.length > 5) return word.slice(0, -3);
  if (word.endsWith('ed') && word.length > 4) {
    const s = word.slice(0, -2);
    if (s.length > 3 && s[s.length - 1] === s[s.length - 2]) return s.slice(0, -1);
    return s;
  }
  if (word.endsWith('es') && word.length > 4 && 'sxzho'.includes(word[word.length - 3])) return word.slice(0, -2);
  let out = word;
  if (out.endsWith('s') && !out.endsWith('ss') && out.length > 3) out = out.slice(0, -1);
  if (out.endsWith('e') && out.length > 4) return out.slice(0, -1);
  return out;
}

export function isTestPath(path: string): boolean {
  const low = path.replace(/\\/g, '/').toLowerCase();
  if (TEST_PATH_SUBSTRINGS.some((sub) => low.includes(sub))) return true;
  return TEST_PATH_DIRS.some((dir) => low.startsWith(`${dir}/`) || low.includes(`/${dir}/`));
}

export function isTypeOnlyPath(path: string): boolean {
  const low = path.replace(/\\/g, '/').toLowerCase();
  const base = low.slice(low.lastIndexOf('/') + 1);
  return TYPE_ONLY_EXTENSIONS.some((ext) => low.endsWith(ext)) || TYPE_ONLY_BASENAMES.some((b) => base === b);
}

export function isTypePath(path: string): boolean {
  const low = path.replace(/\\/g, '/').toLowerCase();
  return isTypeOnlyPath(low) || TYPE_PATH_DIRS.some((dir) => low.startsWith(`${dir}/`) || low.includes(`/${dir}/`));
}

export function isHttpRoutePath(path: string): boolean {
  const low = path.replace(/\\/g, '/').toLowerCase();
  const base = low.slice(low.lastIndexOf('/') + 1);
  if (HTTP_ROUTE_BASENAMES.some((b) => base === b)) return true;
  return HTTP_ROUTE_DIRS.some((dir) => low.startsWith(`${dir}/`) || low.includes(`/${dir}/`));
}

export function isNonProdPath(path: string): boolean {
  const low = path.replace(/\\/g, '/').toLowerCase();
  if (low.slice(low.lastIndexOf('/') + 1).includes('.min.')) return true;
  return NON_PROD_DIRS.some((dir) => low.startsWith(`${dir}/`) || low.includes(`/${dir}/`));
}

export function isCoreLibPath(path: string): boolean {
  const low = path.replace(/\\/g, '/').toLowerCase();
  return CORE_LIB_DIRS.some((dir) => low.startsWith(`${dir}/`) || low.includes(`/${dir}/`));
}
