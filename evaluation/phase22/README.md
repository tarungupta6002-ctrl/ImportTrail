# Phase 2.2 browser search benchmark

The frozen corpus is the original Antigravity 94-query evaluation: 52 ImportTrail/Vyntra queries, 30 external queries, and 12 fresh external queries. Expected paths and answer-line labels are unchanged. `corpus.json.gz` includes the historical source chunks and lexical candidates needed to replay the exact workload without downloading repositories or uploading code. External source attribution and revisions are in each repository's `provenance`; licenses are in `licenses/`. ImportTrail and Vyntra snapshots came from the user-authorized project evaluation.

The historical Vyntra workload contains **1,679 chunks**. A new scan of the current local checkout at the same Git revision produced 1,686: eight additional `scratch/` files (+8), and `src/hooks/use-category-products.ts` had eight rather than nine chunks (-1). The historical snapshot, not a filtered new scan, is used for both sides. Personal/vendor emails, placeholder phone numbers, and personal demo names inside the checked-in `corpus.json.gz` were replaced with synthetic placeholders (`example.com`, zeroed digits, `Demo Store`) while keeping the original corpus locally for audit comparison; no API keys, tokens, or local account paths are included.

## Reproduce

1. Install the project's existing dependencies and start the frontend with `npm run dev` in `frontend/`.
2. Launch a dedicated Chrome or Edge instance with `--headless=new --remote-debugging-port=9222 --user-data-dir=<temporary-profile> --no-first-run about:blank`. Keep this debugging endpoint bound to localhost. On Windows launch background helpers with `Start-Process -WindowStyle Hidden`.
3. From the repository root run:

   ```text
   node evaluation/phase22/browser_benchmark.mjs --output evaluation/phase22/before.json --backend wasm
   ```

4. Repeat on the candidate revision with the same browser, machine, power mode, corpus, origin, cached model assets, isolation headers, and background workload. Do not run builds/tests during inference. Include `--repeat` to measure unchanged-input reuse separately. `--backend auto` tests GPU selection and WASM fallback. Keep explicit WASM measurements separate from backend changes.
5. Compare results:

   ```text
   node evaluation/phase22/compare.mjs evaluation/phase22/before.json evaluation/phase22/after.json
   ```

`--url`, `--debug`, and `--fixture` allow different local ports or corpus locations. Model loading (including warm-up in the optimized implementation), initial indexing, and repeated indexing are timed separately. Use load plus index for end-to-end startup comparison. No embedding vectors are reused for initial indexing; model asset HTTP/Cache API caching is a separate concern. Each repository gets a new worker. The legacy benchmark takes 30 candidates from each retriever; the product UI takes 20. This difference is preserved and disclosed rather than silently changing the old benchmark.

The runner records actual main-thread JS heap snapshots when Chromium exposes them. These **exclude worker WASM allocations, GPU memory, and total browser RSS** and are not peak memory claims. Vector storage can additionally be calculated as unique inputs × 384 × 4 bytes. Full process/GPU peak memory and physical mobile-device performance need separate measurements.

`import_legacy.py <scratch-directory>` regenerates the compressed fixture from the original two input JSON files and copies external licenses. It contains no hardcoded account paths. Run it on Windows with `.venv\Scripts\python.exe`. The fixture is deterministic gzip (`mtime=0`). Only the corpus import requires those historical files; routine replay uses the checked-in corpus.

## Measured outcome (Windows, Headless Chromium 159)

The original q8 WASM baseline (`before-wasm.json`) ran with `crossOriginIsolated = false` (**1 WASM thread**) and indexed Vyntra's 1,679 chunks in 420.45 s (cached model load 1.65 s). The accepted historical-order q8 WASM worker (`after-historical-batches.json`) ran with `crossOriginIsolated = true` (**4 WASM threads via `COOP`/`COEP`**) and indexed the same chunks in 103.61 s (4.06× faster; independent re-verification measured 122.18 s, 3.44× faster), loaded cached assets and warmed the model in 1.06–1.19 s, and reindexed unchanged inputs in 0.26–0.73 s. **Most of the multi-fold speedup comes from multi-threaded WASM via isolation headers; browsers without `COEP: credentialless` support (e.g., Safari) fall back cleanly to single-thread WASM (~420 s on 1,679 chunks).** A fresh Chrome profile loaded and warmed the q8 model in 14.66 s; unloading and reloading it in the same profile took 0.96 s. The pinned q8 model and WASM runtime total approximately 28 MB. Network transfer time varies by connection and cache state. Main-thread JavaScript heap after Vyntra was about 37.2 MiB (39.0 MB) in Codex's run and 18.98 MB in the independent run versus 66.3 MiB (69.5 MB) in the baseline run; this excludes worker WASM and GPU allocations and is not a peak or whole-browser memory measurement. Unique vectors for 1,679 chunks are at most 2.58 MB (1,679 × 384 × 4 bytes), excluding model/session and metadata.

All 94 queries completed. Of 75 answerable queries, Top-1 was 69 and Top-3 was 74 before and after; MRR was 0.9467. No-answer false Best Matches remained 0/19. One nanoid query retained the same top path and highlight but lost its Best Match badge (56/56 correct badges before, 55/55 after). This reflects numerical score margins and remains a limitation. The fp16 WebGPU experiment took 182.91 s on Vyntra and fell to 67/75 Top-1; it is not the default. fp32 WebGPU was stopped after more than two minutes on fewer than 203 ImportTrail chunks on the Intel integrated adapter. Experimental results are retained for review. Other hardware may differ.

The seven extra chunks in a fresh Vyntra scan were traced to eight additional `scratch/` source files and one fewer chunk in `src/hooks/use-category-products.ts`; the frozen 1,679-chunk corpus was used in every comparison. Results from the intermediate inference-order experiments are retained as separate JSON files. No corpus was reduced to improve speed.
