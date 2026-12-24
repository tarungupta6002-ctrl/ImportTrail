import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    {
      name: 'prune-unused-onnx-wasm',
      // Transformers.js defaults ONNX_ENV.wasm.wasmPaths to the pinned jsDelivr CDN
      // release, so Vite's statically detected ort-wasm-*.wasm copy (26+ MB) is unused
      // and would bloat the staged Studio bundle and PyPI wheel.
      generateBundle(_, bundle) {
        for (const key of Object.keys(bundle)) {
          if (/^assets\/ort-wasm-.*\.wasm$/i.test(key)) {
            delete bundle[key];
          }
        }
      },
    },
  ],
  worker: {
    format: 'es',
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'react-vendor', test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/ },
            { name: 'xyflow-vendor', test: /node_modules[\\/]@xyflow[\\/]/ },
            { name: 'dagre-vendor', test: /node_modules[\\/]@dagrejs[\\/]/ },
          ],
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' },
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
  },
});
