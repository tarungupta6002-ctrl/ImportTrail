# ImportTrail repository instructions

- Use `.venv\Scripts\python.exe` for every Python, pip, pytest, and build command on Windows.
- Keep scanner behavior deterministic and paths relative to the requested root.
- Add tests when changing scanner behavior or CLI output.
- Run `.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp` and `.venv\Scripts\python.exe -m build --no-isolation` before committing.
- Run `npm test`, `npm run typecheck`, and `npm run build` in `frontend/` before committing frontend changes.
- Phase 4 requires explicit user approval. ML, RAG, and GraphRAG also require explicit user approval.
