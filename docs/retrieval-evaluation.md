# Reading the retrieval results

ImportTrail first selects code evidence. Only a separate, approved generation request asks a model to turn that evidence into an answer. A top-five retrieval hit can still miss the file needed to explain *why* a feature behaves a certain way.

## Offline comparison on previously unseen repositories

The January 2027 evaluation compared the [previous hosted code](https://github.com/tarungupta6002-ctrl/ImportTrail/commit/b5d4b04) with the [frozen candidate](https://github.com/tarungupta6002-ctrl/ImportTrail/commit/e88916b). The four repositories were `kutt`, `ni`, `takenote` and `path-to-regexp`. Of the 80 questions, 68 were answerable, including 24 that required evidence across multiple steps. The other 12 were unsupported. These numbers come from the project’s local evaluation reports. The raw run files are outside this repository.

| Measure | Previous | Frozen candidate |
| --- | ---: | ---: |
| Expected file ranked first | 46/68 | 50/68 |
| Expected file in the top five | 59/68 | 65/68 |
| All required evidence present | 49/68 | 54/68 |
| Complete evidence on multi-hop questions | 12/24 | 12/24 |
| Answerable questions refused locally | 9/68 | 3/68 |
| Unsupported or misleading questions refused locally | 7/12 | 11/12 |

Complete multi-hop coverage stayed flat even as more questions had an expected file in the top five. The sample covers four JS/TS projects, so the aggregate cannot predict performance on a particular repository.

## Where the answer can still go wrong

For a startup-order question, the candidate omitted the file that registered the middleware. Without that file, matching individual route handlers can leave the application-wide order unclear. For an unsupported technology, a partial word match can look like evidence even when the named dependency is missing.

Two later changes addressed [substring collisions in technology names](https://github.com/tarungupta6002-ctrl/ImportTrail/commit/249b056) and [evidence budgets for startup questions](https://github.com/tarungupta6002-ctrl/ImportTrail/commit/4499af8). After the failures were reviewed, the same questions became a **regression suite**. The later offline run recovered the startup file and refused all 12 unsupported questions. Multi-hop coverage was 14/24. The final two fixes were verified through evidence previews without repeating paid answer generation.

For the earlier comparison of embedding methods on a different fixture, see [Milestone 7](evaluation-milestone7.md). For help interpreting an individual result, see [AI chat](rag.md#ask-in-english-or-hinglish).
