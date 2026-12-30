# Live wiki verification, Stage 1 (three public repositories)

gemini-3.1-flash-lite, digest 7893cba783d3c55cbec38a5aa6b4c4c4, 12 requests, 10 RPM, no retries.
11 replies accepted, 1 failed with HTTP 503 (Next.js Auth page, not resent). The run stopped there;
the five requests not yet sent were then sent once each (`run --resume`). About $0.014 by reported
usage; the run counts $0.0178 by assuming the worst case for the failed request.

Graded by reading each page as displayed and checking its main claims against the source. Not every
sentence was checked, and this is one reviewer's judgement.

| Repository | Accuracy and citations | Topic selection | Missing core functionality |
|---|---|---|---|
| nestjs-boilerplate | Overview misleading on the database (see Stage 2) | Weak: core auth is a "code area", a Home controller is a "feature" | Overview never says it is a REST API and skips auth, users, files and Mongoose. Users page misses its endpoints (controller not in the excerpts). Files page misses upload. |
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

# Stage 2: the 15 frozen questions

Digest f96d5a588d38e891812b2f906f08c2c0. 10 requests dispatched once each, no retries: 6 answered,
2 timed out (45 s), 2 got HTTP 503. About $0.016 by reported usage, $0.032 counting the worst case for
the four failures. One follow-up had no earlier answer to build on and was not sent.

| Repository | Question | Outcome | Grade and notes | Wiki summary sent |
|---|---|---|---|---|
| NestJS | What does it do, where does it start? | answered | Partial. Says `data-source.ts` configures the database connection; only migration scripts use it, the app uses TypeOrmConfigService or Mongoose. Misses `src/main.ts`. | yes |
| NestJS | Register with email and password? | answered | Good. Omits the route and password hashing. | yes |
| NestJS | Login request to access token? | answered | Wrong subject: describes Facebook social login, never mentions email login. | no |
| NestJS | How is the token refreshed? | timeout | No answer. | no |
| NestJS | Stripe payments? | refused by gate | Correct. | - |
| Next.js | What does it do, which page first? | refused by gate | Wrong refusal. | - |
| Next.js | How does a user sign in? | timeout | No answer. | no |
| Next.js | Subscribe to saved subscription? | 503 | No answer. | no |
| Next.js | And if cancelled? | not sent | No earlier answer. | no |
| Next.js | Push notifications? | refused by gate | Correct. | - |
| valtio | What is it for, main functions? | answered | Partial. Omits subscribe, snapshot, ref. Says `batch` ensures atomicity; its cited doc comment says writes are visible at once. | no |
| valtio | Create state and read it in React? | answered | Good. | no |
| valtio | Proxy change to re-render? | answered | Mostly right; skips how the write reaches the subscriber. | no |
| valtio | And how is subscribe notified? | 503 | No answer. | no |
| valtio | PostgreSQL? | refused by gate | Correct. | - |

Of 12 answerable questions: 2 good, 3 partial, 1 wrong, 6 unanswered (4 provider errors, 1 not sent,
1 false refusal). All 3 unsupported questions were refused. Follow-ups: 0 of 3 answered.

Hallucinations found: the two statements above. Citation support: every cited ID exists, but the
checks do not test meaning, and both false statements carry citations.

# Root causes

Traced offline; nothing was changed.

1. Sentence filter (19 removals in Stage 1): 8 had no citation (mostly summaries); 5 were rejected for
   starting "This repository/project/codebase" outside the overview, cited or not; 3 by keyword rules
   ("secure", "verify", "ensures"); 2 because "JavaScript" is read as a code identifier; 1 shared no word.
2. Project questions: the rule accepts only listed words. "page", "visitor" (Next.js) and "functions"
   (valtio) disqualify it, so one is refused and the other ranks the documentation website first.
3. Ranking by shared words: three social providers repeat "login" and "access token" (their own
   provider token), crowding out `validateLogin` and the email login handler.
4. Overview files are those nothing imports, which favours tool configs over entry points and core
   modules. In a library without routes the website folder becomes a top area.
5. Wiki context reached the model 2 of 10 dispatched times (2 of 11 frozen payloads). Six had no cached
   page sharing a top file (only 3 pages per repository were generated here). Three found a page, but the
   summary was dropped because code evidence had already filled the 10,000-token ceiling.
6. Availability: 5 of 22 dispatched requests across both stages failed (timeout or 503). The product's
   hosted chat timeout is 25 s, shorter than the 45 s used here. Response times were not recorded.

Whether the summaries changed an answer was not tested (no run without them). For NestJS question 1 the
cached page also added source excerpts.
