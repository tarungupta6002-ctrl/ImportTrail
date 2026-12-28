// Embed exported chunks and questions with the product's MiniLM input format, fully offline.
// node embed.mjs WORK_DIR MODELS_DIR THREADS [FILTER]
// MODELS_DIR must already hold Xenova/all-MiniLM-L6-v2; this script never downloads anything.
// Output: WORK_DIR/vectors/<suite>__<repo>.bin, Float32 rows: chunks then questions.
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [work, models, threads = '4', filter = ''] = process.argv.slice(2);
const frontend = fileURLToPath(new URL('../../frontend/', import.meta.url));
const load = path => import(pathToFileURL(join(frontend, path)));
const { env, pipeline } = await load('node_modules/@huggingface/transformers/dist/transformers.node.mjs');
const { chunkInput } = await load('src/ml/embeddingPlan.ts');
env.allowRemoteModels = false;
env.localModelPath = models;
const extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
  dtype: 'q8', device: 'cpu', session_options: { intraOpNumThreads: Number(threads) },
});
const countTokens = text => extractor.tokenizer(text, { truncation: false }).input_ids.dims[1] - 2;
async function encode(texts) {
  const output = await extractor(texts, { pooling: 'mean', normalize: true });
  const rows = texts.map((_, i) => Float32Array.from(output.data.subarray(i * 384, (i + 1) * 384)));
  output.dispose();
  return rows;
}

mkdirSync(join(work, 'vectors'), { recursive: true });
for (const file of readdirSync(join(work, 'chunks')).filter(name => name.includes(filter)).sort()) {
  const target = join(work, 'vectors', file.replace('.json', '.bin'));
  if (existsSync(target)) continue;
  const { chunks, questions } = JSON.parse(readFileSync(join(work, 'chunks', file), 'utf8'));
  const started = performance.now();
  const inputs = chunks.map(chunk => chunkInput(chunk, { countTokens }));
  const unique = [...new Set(inputs)].sort((a, b) => a.length - b.length);
  const vectors = new Map();
  for (let i = 0; i < unique.length; i += 8) {
    const batch = unique.slice(i, i + 8);
    (await encode(batch)).forEach((row, j) => vectors.set(batch[j], row));
  }
  const rows = new Float32Array((chunks.length + questions.length) * 384);
  inputs.forEach((input, i) => rows.set(vectors.get(input), i * 384));
  for (const [i, question] of questions.entries()) rows.set((await encode([question]))[0], (chunks.length + i) * 384);
  writeFileSync(`${target}.tmp`, Buffer.from(rows.buffer));
  renameSync(`${target}.tmp`, target);
  console.log(file, chunks.length, 'chunks', ((performance.now() - started) / 1000).toFixed(1), 's');
}
