import { describe, expect, it } from 'vitest';

import { TEST_VERB_RE } from './hybridRank';
import rules from './ranking_rules.json';
import {
  CLASS_INTENT_WORDS,
  CONCEPT_EQUIVALENTS,
  CORE_LIB_DIRS,
  HTTP_ROUTE_BASENAMES,
  HTTP_ROUTE_DIRS,
  NON_PROD_DIRS,
  NON_PROD_INTENT_WORDS,
  ROLE_MULTIPLIERS,
  ROUTE_INTENT_WORDS,
  SCRIPT_INTENT_WORDS,
  STOP_WORDS,
  TEST_INTENT_WORDS,
  TEST_PATH_DIRS,
  TEST_PATH_SUBSTRINGS,
  TYPE_INTENT_WORDS,
  TYPE_ONLY_BASENAMES,
  TYPE_ONLY_EXTENSIONS,
  TYPE_PATH_DIRS,
  isCoreLibPath,
  isHttpRoutePath,
  isNonProdPath,
  isTestPath,
  isTypeOnlyPath,
  isTypePath,
  stemToken,
} from './rankingRules';
import { roleMultiplier } from './hybridRank';

describe('rankingRules shared parity with backend ranking_rules.json', () => {
  it('matches every stop-word, intent set, concept equivalent, path marker, and multiplier', () => {
    expect([...STOP_WORDS].sort()).toEqual([...rules.stop_words].sort());
    expect(CONCEPT_EQUIVALENTS).toEqual(rules.concept_equivalents);
    expect([...TEST_INTENT_WORDS].sort()).toEqual([...rules.test_intent_words].sort());
    expect([...SCRIPT_INTENT_WORDS].sort()).toEqual([...rules.script_intent_words].sort());
    expect([...CLASS_INTENT_WORDS].sort()).toEqual([...rules.class_intent_words].sort());
    expect([...TYPE_INTENT_WORDS].sort()).toEqual([...rules.type_intent_words].sort());
    expect([...ROUTE_INTENT_WORDS].sort()).toEqual([...rules.route_intent_words].sort());
    expect([...NON_PROD_INTENT_WORDS].sort()).toEqual([...rules.non_prod_intent_words].sort());
    expect([...NON_PROD_DIRS]).toEqual(rules.non_prod_dirs);
    expect([...TEST_PATH_SUBSTRINGS]).toEqual(rules.test_path_substrings);
    expect([...TEST_PATH_DIRS]).toEqual(rules.test_path_dirs);
    expect([...TYPE_ONLY_EXTENSIONS]).toEqual(rules.type_only_extensions);
    expect([...TYPE_ONLY_BASENAMES]).toEqual(rules.type_only_basenames);
    expect([...TYPE_PATH_DIRS]).toEqual(rules.type_path_dirs);
    expect([...HTTP_ROUTE_BASENAMES]).toEqual(rules.http_route_basenames);
    expect([...HTTP_ROUTE_DIRS]).toEqual(rules.http_route_dirs);
    expect([...CORE_LIB_DIRS]).toEqual(rules.core_lib_dirs);
    expect(ROLE_MULTIPLIERS).toEqual(rules.role_multipliers);
  });

  it('matches backend stemmer parity vectors', () => {
    for (const [input, expected] of rules.stemmer_parity_cases) {
      expect(stemToken(input), `stemToken(${input})`).toBe(expected);
    }
  });

  it('matches path classification and intent-aware roleMultiplier semantics', () => {
    expect(isTestPath('test-d/index.test-d.ts')).toBe(true);
    expect(isTestPath('__tests__/patch.js')).toBe(true);
    expect(isTestPath('src/core/runtime.ts')).toBe(false);
    expect(isTypeOnlyPath('src/index.d.ts')).toBe(true);
    expect(isTypePath('src/types/external.ts')).toBe(true);
    expect(isHttpRoutePath('src/app/api/orders/[id]/route.ts')).toBe(true);
    expect(isNonProdPath('docs/resources/js/copy.js')).toBe(true);
    expect(isNonProdPath('benchmark/bulk/code/sample.js')).toBe(true);
    expect(isNonProdPath('examples/basic.js')).toBe(true);
    expect(isNonProdPath('src/core/finalize.ts')).toBe(false);
    expect(isCoreLibPath('src/core/finalize.ts')).toBe(true);

    expect(roleMultiplier('tests for patches plugin', '__tests__/patch.js', new Set(['tests', 'patches', 'plugin']))).toBe(1.3);
    expect(roleMultiplier('tests for patches plugin', 'src/plugins/patches.ts', new Set(['tests', 'patches', 'plugin']))).toBe(0.82);
    expect(roleMultiplier('type declarations for external types', 'src/types/external.ts', new Set(['type', 'types', 'declarations', 'external']))).toBe(1.3);
    expect(roleMultiplier('how does auth work', 'src/app/api/auth/route.ts', new Set(['auth']))).toBe(0.8);
    expect(roleMultiplier('how does api route auth work', 'src/app/api/auth/route.ts', new Set(['api', 'route', 'auth']))).toBe(1.08);
    expect(roleMultiplier('how does auth work', 'src/lib/auth.ts', new Set(['auth']))).toBe(1.16);
  });

  it('treats minified bundles as non-production like the backend', () => {
    expect(isNonProdPath('lib/widget.min.js')).toBe(true);
    expect(isNonProdPath('src/min.ts')).toBe(false);
    expect(isNonProdPath('src.min.d/widget.ts')).toBe(false);
  });

  it.each([
    ['How does the matcher test paths', true],
    ['does isMatch test a value', true],
    ['how does the router test whether a path matches', true],
    ['does the login test cover expired sessions', false],
    ['does this package test suite run in parallel', false],
    ['where are the test files', false],
  ])('classifies "test" as a verb like the backend: %s', (question, isVerb) => {
    expect(TEST_VERB_RE.test(question)).toBe(isVerb);
  });
});
