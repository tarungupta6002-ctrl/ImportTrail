# Wiki and chat polish

Offline. No model was called; feature pages and the chat answer replay replies saved from the approved run.

## Changes

- Diagrams: files grouped by folder above 9 files, direction chosen by shape, zoom controls, full screen,
  and the connections as a text list.
- Page titles are built from each repository's routes, files and package name.
- Citations are numbered per file, with one source entry per file listing its line ranges.
- The source view highlights the cited ranges with syntax colouring, inside the other excerpts held of that file.
- Overview cards, previous/next, a short glossary of role words, sticky page picker on phones.
- Chat starts on the first provider the server names a model for; wiki follow-ups fall back to the wiki model.
- Answers are asked to open with a short plain-language reply. Not checked against a live model.

## Browser-score retrieval regression (after the resolver fix)

One question accounts for all of it: `kutt-1`, "What happens to short links after they expire?".
With imports resolved, graph expansion reaches route files, which take room in the 10,000 token budget,
and `batchRemove` in `link.queries.js` no longer fits. Removing or narrowing the added route-prefix excerpt
did not restore it. Ranking was not tuned for a single development question, and the evidence gate is
unchanged: the same questions are accepted and wrong-repository accepts stay at 9/232.

The answer-prompt change leaves every retrieval number as it was after the resolver fix.

## Limits

- On a phone a wide diagram is clipped at the sides; drag it or open full screen.
- A citation's highlight is the range the model was given and cited, not a single line inside it.
- `lexicalSync.test.tsx` timed out under parallel load; its first lookup now waits up to 8 seconds.

## Screenshots

`PREFIX=after- node evaluation/wiki_ui/polish_screenshots.mjs REPO` writes `screenshots/polish/`
(not committed): overview, feature page, diagram, full screen, source and answer, light and dark,
desktop and mobile.
