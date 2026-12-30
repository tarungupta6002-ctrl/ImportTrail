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

## Stage 2: preview only, not sent

Digest 44cfac76f1a7aeaae54669e30f29b01c, 12 requests (3 questions stop at the evidence gate),
about 106,421 input tokens, at most 12,288 output, worst case $0.045, cap $0.05. 10 of the 12 carry
a real Wiki summary. 21 of 28 expected files are in the evidence.
