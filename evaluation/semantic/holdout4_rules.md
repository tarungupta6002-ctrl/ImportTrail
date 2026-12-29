# holdout4: rules frozen before any retrieval

Everything here, the questions, the evaluator and the live sample were fixed before a query ran on these 16
repositories. `holdout4.sha256` lists the hashes. Each mode runs once. Thresholds, product code and questions do not
change after the results are seen.

**Suite.** 96 valid questions (6 per repository: 3 in beginner language, 3 naming a symbol), 32 unsupported (16 unrelated,
16 plausible but absent from that repository), 192 wrong-repository pairs, 16 follow-ups with history, reported separately.
Every question has hand-read lines, a one-line fact and code tokens. Pairs use seed 17 and skip repositories that really
answer each other's questions (the two shops; the three apps with sign-in; the two command runners).

**Modes.** Default is `production`; Semantic is `integrated`. Limits are 6 items, 8,000 characters, 4,000 input tokens.

**Definitions.**
- Strong is sent to a provider. Weak is shown to the user but never sent. None shows nothing.
- Right file: an expected file is in the evidence. Complete: at least 80% of the expected lines are in the serialized
  payload, compared as text with the source file. All facts: every fact token is in the code of an expected file.
- False acceptance: Strong on an unsupported or wrong-repository question. Weak is listed beside it, not added to it.
- False rejection: None on a valid question. Weak plus None is listed as "not sent".
- Parity: preview evidence equals sent evidence, and a changed evidence digest, consent digest or question is refused
  before the provider is called. Any failure is a defect to report.

**Intervals.** Rates use 95% Wilson intervals. Differences (Semantic minus Default, paired) use a 95% bootstrap over whole
repositories, 10,000 resamples, seed 4105. The 192 pairs reuse questions, so their Wilson intervals are optimistic.

**Decision.** Semantic becomes a candidate for the default only if all four hold; otherwise it stays optional.
1. Live: correct answers with Semantic are not fewer than with Default on the same 48 valid questions.
2. Live: wrong or invented answers with Semantic are fewer than with Default over the 80 questions.
3. Offline: wrong-repository false acceptances are at most half of Default's (192 pairs).
4. Offline: unsupported false acceptances are not higher than Default's (32 questions).

Offline results can rule the change out but never approve it, because 1 and 2 need the live test.

**Live sample.** `holdout4_live_plan.json`, drawn from the suite with seed 4104: 48 valid, 16 unsupported, 16
wrong-repository. Both modes answer the same 80 questions; only Strong evidence causes a call. Stability repeats use the
first 10 valid questions in `stability_order` that are Strong, per mode (20 calls). At most 180 planned calls and 20 retries;
every retry counts toward the 200-call and $0.50 limits. An answer is correct when it states the frozen fact, contradicts
nothing in the expected lines and cites an expected file. Grading is done without seeing the mode.
