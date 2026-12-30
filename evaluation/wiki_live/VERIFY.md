# Live wiki verification, Stage 1 (three public repositories)

gemini-3.1-flash-lite, digest 7893cba783d3c55cbec38a5aa6b4c4c4, 12 requests, 10 RPM, no retries.
11 replies accepted, 1 failed with HTTP 503 (Next.js Auth page, not resent). The run stopped there;
the five requests not yet sent were then sent once each (`run --resume`). About $0.014 by reported
usage; the run counts $0.0178 by assuming the worst case for the failed request.

Graded by reading each page as displayed and checking its main claims against the source. Not every
sentence was checked, and this is one reviewer's judgement.

| Repository | Accuracy and citations | Topic selection | Missing core functionality |
|---|---|---|---|
| nestjs-boilerplate | No false statement found | Weak: core auth is a "code area", a Home controller is a "feature" | Overview never says it is a REST API and skips auth, users, files and Mongoose. Users page misses its endpoints (controller not in the excerpts). Files page misses upload. |
| nextjs-subscription-payments | No false statement found | Fair | Overview skips sign-in, pricing and checkout. Auth page absent (503). Webhook page does not say what writes to the database. |
| valtio | No false statement found | Poor: the documentation website is one of three areas | Overview never mentions useSnapshot, snapshot or subscribe. Vanilla page is mostly small helpers. |

Beginner friendliness: plain wording, terms explained. Openings are weak where the summary was removed.

Findings, not fixed (retrieval and generation were not tuned):

1. The validator removed 19 sentences. Uncited summaries account for several, but true cited ones went
   too: the S3 signed link (nestjs files), "the proxy tracks updates" and "React and vanilla" (valtio
   overview), "uses Valtio to create a proxy" (valtio website).
2. Overview excerpts favour configuration files; "Where to start reading" lists .hygen.js,
   commitlint and eslint configs first.
3. The NestJS overview diagram is tangled and partly outside its frame on desktop.

Stage 2 preview (not sent): 11 requests, digest f96d5a588d38e891812b2f906f08c2c0, worst case $0.044.
Real summaries reach 2 of the 11 (nestjs beginner-1 and beginner-2); for beginner-1 the cached page
also adds source excerpts.
