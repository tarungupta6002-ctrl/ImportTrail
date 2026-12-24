/** Compare actual retrieval results, including Best Match and highlight stability. */
import { readFileSync } from 'node:fs';
const [beforePath, afterPath] = process.argv.slice(2);
if (!beforePath || !afterPath) throw Error('Usage: node evaluation/phase22/compare.mjs BEFORE AFTER');
const before = JSON.parse(readFileSync(beforePath, 'utf8').replace(/^\uFEFF/, ''));
const after = JSON.parse(readFileSync(afterPath, 'utf8').replace(/^\uFEFF/, ''));
function metrics(result) {
  const rows = Object.values(result.repos).flatMap(r => r.rows);
  const answerable = rows.filter(r => r.expected.length);
  const noAnswer = rows.filter(r => !r.expected.length);
  const best = rows.filter(r => r.best);
  return { queries: rows.length, answerable: answerable.length,
    top1: answerable.filter(r => r.rank === 1).length,
    top3: answerable.filter(r => r.rank && r.rank <= 3).length,
    mrr: answerable.reduce((sum, r) => sum + (r.rank ? 1 / r.rank : 0), 0) / answerable.length,
    best: best.length, correctBest: best.filter(r => r.expected.includes(r.best)).length,
    falseBestNoAnswer: noAnswer.filter(r => r.best).length, noAnswer: noAnswer.length };
}
const changes = [];
for (const [repo, old] of Object.entries(before.repos)) {
  const next = after.repos[repo];
  if (!next || old.chunks !== next.chunks) throw Error('Corpus mismatch: ' + repo);
  for (const row of old.rows) {
    const candidate = next.rows.find(q => q.id === row.id);
    if (!candidate || JSON.stringify(row.expected) !== JSON.stringify(candidate.expected)) throw Error('Ground truth mismatch: ' + row.id);
    if (row.rank !== candidate.rank || row.best !== candidate.best || JSON.stringify(row.top) !== JSON.stringify(candidate.top))
      changes.push({ repo, id: row.id, before: row, after: candidate });
  }
}
console.log(JSON.stringify({ before: metrics(before), after: metrics(after), changes,
  timing: Object.fromEntries(Object.keys(before.repos).map(repo => [repo,
    { beforeMs: before.repos[repo].indexMs, afterMs: after.repos[repo].indexMs,
      speedup: before.repos[repo].indexMs / after.repos[repo].indexMs }])) }, null, 2));
