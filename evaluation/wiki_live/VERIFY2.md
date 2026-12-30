# Live wiki verification, second set (three unseen repositories)

fastify/demo, vercel/ai-chatbot and sindresorhus/p-queue; questions and expected files frozen in
`verify2_questions.json` (commit f21f7fd). Nothing was tuned.

## Stage 1: Wiki pages

gemini-3.1-flash-lite, digest b02f6e85bffd956d1fe0fa00d24cd4c8, 11 requests, 10 RPM, no retries.
10 replies accepted, 1 timed out at 45 s (ai-chatbot page titles; not resent). The run stopped there;
the six requests never dispatched were then sent once each (`run --resume`). $0.0127 by reported
usage; $0.0161 counting the worst case for the failed request.

Graded by one reviewer against the source. Main claims were checked, not every sentence.

| Page | Accuracy and citations | Completeness | Beginner friendliness |
|---|---|---|---|
| fastify Overview | Minor slip: says scripts create and drop tables; they create and drop the database. | Never mentions login, sessions or users. | Clear. Diagram clipped on desktop. |
| fastify Login | No false statement found. | Good. Omits the session check on other routes. | Good. |
| fastify Tasks ("Assign") | **False:** says a PATCH method updates `assigned_user_id`. Assignment is `POST /:id/assign`; PATCH is the general update. | Covers 1 of 10 routes in the file and lists only that one. | Clear but thin. |
| ai-chatbot Overview | No false statement found. | Nothing on sending a message or streaming a reply. | Clear. Diagram unreadable (40 connections). |
| ai-chatbot Chat | No false statement found. | **Never describes `POST /api/chat`**; its handler was not in the excerpts. | Summary opens with a dangling "It includes". |
| ai-chatbot Auth | Sign-out claim cites a one-line re-export that does not show it. | No registration or login actions. | A removed sentence leaves "These details" dangling. |
| p-queue Overview | **False:** says a timeout stops the task. Its cited lines say the task keeps running unless it handles its signal. | Never introduces `add()`. | Clear. |
| p-queue Core | No false statement found. | Mostly the priority queue; `PQueue` add and run are not explained. | Summary opens with a dangling "It includes". |

Citations: every cited ID exists. Both false statements carry citations and passed the claim checks.

**Removed sentences: 4, and all 4 were true.** Two summaries were cut for speaking about the whole
repository on a feature page, "When a user logs in, their ID and type are added to this token" as
behaviour the code does not show, and "zero dependencies" by the absence rule added in d9fd811.

## Wiki topics

**Automatic (planner):**

- fastify: User, Assign, Home, Login, Plugins, Schemas, Core, Scripts, Routes. Task management, the
  main feature, appears only as "Assign"; "Home" is listed as a feature.
- ai-chatbot: Chat, Auth, Document, Message, Model, History, Suggestion, Vote, File and six code
  areas. Fair coverage. Registration actions fall under "Other Modules".
- p-queue: Core, Test D. Weak: type tests are one of two topics, and the reading list starts with
  `bench.ts`.

**Manually selected for this run:** fastify Login and Assign; ai-chatbot Chat and Auth (the same two
the planner put first); p-queue Core. The choice can favour Wiki context in Stage 2.

Screenshots: `out/verify2/screenshots` (11 images; desktop pages and mobile overviews), replayed from
the saved replies with a mock model.

## Stage 2: the 15 frozen questions

Digest 44cfac76f1a7aeaae54669e30f29b01c. 12 requests sent once each, 12 answered, no failures, $0.0285.
Three questions stopped at the evidence gate. Same grading method as Stage 1.

| Repository | Question | Grade | Notes | Wiki summaries |
|---|---|---|---|---|
| fastify | What does it do, where does it start? | Good | | 1 |
| fastify | How are passwords stored safely? | **Wrong refusal** | Gate found no evidence; `password-manager.ts` answers it. | - |
| fastify | Login to saved session | Good | | 0 |
| fastify | Checked on later requests? | Partial | Says the hook runs on every request; it covers only `/api` routes. | 0 |
| fastify | Email on assignment? | Correct | Passed the gate; the model said the code has no such logic. | 1 |
| ai-chatbot | What does it do, first page? | **Wrong on the page** | Says visitors see the login page. They are signed in as a guest and see the chat. `proxy.ts` was not in the evidence. | 2 |
| ai-chatbot | Create an account | Good | A true step was removed, leaving the numbering 1, 2, 4. | 2 |
| ai-chatbot | Message sent until saved | Partial | Admits the server half is missing: `api/chat/route.ts` was not in the evidence. | 1 |
| ai-chatbot | What limits messages? | Partial | Only the IP limit. Misses the hourly limit per user in `entitlements.ts`. | 1 |
| ai-chatbot | Stripe? | Correct | Refused by the gate. | - |
| p-queue | What is it for, main features? | Good | True "zero dependencies" item removed. | 0 |
| p-queue | Limit concurrent tasks | Good | | 2 |
| p-queue | From add to finished | Good | | 2 |
| p-queue | How does the rate limit delay? | **Wrong mechanism** | Credits `#scheduleRateLimitUpdate`, which only updates state and emits events. The delay comes from the interval timer and timeout, whose code was not in the evidence. | 2 |
| p-queue | Encrypt task data? | Correct | Refused by the gate. | - |

Of 12 answerable questions: 6 good, 3 partial, 2 wrong on a main point, 1 wrongly refused. Unsupported: 3
of 3 correct. Every cited source exists, but the three false statements also carry citations.

**Did wrong Wiki claims affect answers? No.** Chat receives only page summaries, and both false claims
were in page bodies. The assignment answer correctly names POST. Nine of 12 requests carried a
summary (the preview had 10; the fastify follow-up lost its two once the real earlier answer was
added). Whether summaries helped was not tested. Seven requests carried a cut summary starting "It includes".

**Claim checks across both stages:** 6 sentences removed, all 6 true; 5 false statements found, none
caught. Three of the 6 removals come from the absence rule added in d9fd811.

## Release blockers

1. False statements pass with citations (5). In 3 of the 5 the deciding code was missing from the
   evidence; the p-queue timeout and fastify hook claims were wrong although it was there. Fix: keep a handler's
   declaration with its body, check HTTP method and path claims against known routes, and flag
   "every/all/global" and "stops" claims the cited text contradicts.
2. Main execution paths are missing from the evidence (`POST /api/chat`, `proxy.ts`, the p-queue timers).
   Fix: follow a client call to its route handler, include middleware for "first page" questions, and
   include the functions a chosen function calls.
3. The claim filter removes true sentences (6 of 6). Fix: withdraw or narrow the absence rule, do not cut
   a cited summary for its opening words, and never leave a dangling "It" or "These".
4. A plain question is refused although the answer is in the code. Fix: let word forms and file names
   (password, password-manager) count as evidence, keeping the unsupported-question tests as a guard.
5. Wiki pages miss core functions (1 of 10 task routes; no `add()` in p-queue; type tests as a topic).
   Fix: name topics by route file rather than last URL word, include `/` and `/:id` routes, drop
   type-test and benchmark files.

Not blocking: tangled or clipped desktop diagrams, odd reading order, and provider timeouts (1 of 23 requests).

## Offline fixes for the five blockers

No AI calls. The saved replies and evidence above are unchanged; only the checks and the evidence
selection were rerun. These repositories were used to find the causes, so the numbers below are
development results, not an unbiased estimate.

| Check | Before | After |
|---|---|---|
| True sentences wrongly removed (of the 6) | 6 | 0 |
| False statements in saved replies removed / marked (of 5) | 0 / 0 | 1 / 1 |
| Expected files in the evidence, 15 questions | 21/28 | 26/28 |
| "How are user passwords stored safely?" | refused | accepted, with `password-manager.ts` in the evidence |
| fastify task routes on their Wiki page | 1 of 10 | 10 of 10 |

1. **Claims:** a method and address must match a known route; a statement the cited text denies is
   removed; "every request" and "global" claims get a note when the cited code does not show it.
2. **Evidence:** client code leads to the handler of the address it calls; Next.js middleware joins
   first-page questions; helpers a chosen function calls are added within a fixed size limit.
3. **Filter:** opening words are narrowed instead of deleting the sentence, a check in the code
   supports "checks that ... not", "It" keeps a subject, and numbered lists stay in order.
4. **Gate:** manner words ("safely") are ignored, and "stored/saved/kept" too when the repository
   never uses that verb. The other words must still be found.
5. **Wiki:** route files name topics, `/` and `/:id` are kept, each route is shown with its body,
   README-called methods come first, and type tests and benchmarks are left out.

Still open:

- Three of the five false statements are not caught in the saved text. Their deciding code is now in
  the evidence, but whether a model then answers correctly needs a live run.
- Still missing from the evidence: `lib/ai/entitlements.ts` (the hourly message limit value) and
  `source/priority-queue.ts` for the add-to-finish question.
- Claim checks are text patterns, not proof of meaning.

Earlier holdouts, complete evidence (retrieval only):

| Mode | holdout4 | holdout5 | Wrong accepts |
|---|---|---|---|
| Flag off, keyword only | 54/96, unchanged | 21/56, unchanged | 54/232, unchanged |
| Flag off, browser scores | 52/96, unchanged | 15/56, unchanged | 17/232, unchanged |
| Experimental, keyword only | 61/96, unchanged | **32 to 30** of 56 | 54/232, unchanged |
| Experimental, browser scores | 55/96, unchanged | **17 to 16** of 56 | 9/232, unchanged |

The small loss is a cost of the second fix: added helpers use part of the fixed 10,000-token budget
and can push out lower-ranked code. It was not tuned away, because these sets are already spent.
