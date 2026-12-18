# LLM Handbook

A working engineer's handbook for building, testing, operating and arguing about
LLM systems. Topics are written at three depths — basic, intermediate,
advanced — and examined from **seven seats**: user, coder, tester, system
designer, architect, CEO, and market.

**Read it here → [sagarchry0777.github.io/llm-handbook](https://sagarchry0777.github.io/llm-handbook/)**

## At a glance

- **Goal:** one reference for LLM systems engineering — retrieval, evaluation, inference optimization, agents, training and operations — for engineers preparing for applied-LLM interviews and design reviews.
- **Result:** 47 pages, 42 labs, 47 sims, 5 widgets, 70 diagrams and 67 Python snippets. CI runs every lab and sim in a headless browser and parses every diagram.
- **Conclusion:** worth reading over a course or vendor docs because each topic is argued from its trade-offs and from every seat that pays for the decision, and the labs run the real algorithm on your input instead of animating it. Limits: the Python snippets are not executed in CI, and the ones that are only a piece of a program are marked `# fragment`.
- **Status:** complete. Every module is written and no page is a draft; `npm run check` fails if a page is missing from the Status table below or a count above goes stale.

---

## Why this exists

Most LLM learning material is written for exactly one reader: someone about to
write code. That leaves out the person who has to test a non-deterministic
system, the architect who has to live with the vendor lock-in for three years,
and the executive who has to justify the bill.

Each page here answers all of them, because in an interview — and in a design
review — you get asked from whichever seat the person across the table sits in.

## What it is not

It is not a rewrite of material that already exists elsewhere. It is written
**gap first**: the missing material comes before the tidy material.

---

## Page structure

Most topic pages follow the same eight parts, so you usually know where to look.
A few drop or merge a part where it would be filler.

| Part | Contents |
|---|---|
| 1 · Diagram | The mental model as a picture, before any prose |
| 2 · Design | The components, and why each is load-bearing |
| 3 · Flow | The sequence, in the order it happens |
| 4 · UML | Structure — class, state, or sequence diagram |
| 5 · Example | Code you can run; a piece of a program says `# fragment` on its first line |
| 6 · Depth | Failure modes, behaviour at scale, real trade-offs |
| 7 · From each seat | The topic seen by all seven roles |
| 8 · Interview questions | What gets asked, and the answer sketch |

Every topic page also ends with a **stop condition** — the sentence that tells
you the topic is finished, so reading has an end.

---

## Running it

```bash
npm install
npm run build     # content/*.md -> docs/
npm run serve     # preview on http://localhost:4281
npm run check     # links, slugs, modules, README table and counts
npm run check:diagrams  # parse every Mermaid block (needs a Chromium browser and network)
```

Add a page by adding a markdown file to `content/` with frontmatter:

```markdown
---
title: Quantization
slug: quantization
module: optimization
order: 20
status: live
summary: One line, used in search results and the page description.
---
```

`module` must match an id in `MODULES` in `scripts/build.mjs`; that list also
fixes the order modules appear in the sidebar.

### Diagrams

Fenced ` ```mermaid ` blocks render client-side, and re-render when the reader
switches theme. Flowcharts, sequence diagrams and state diagrams all work.
`npm run check:diagrams` parses every block with the exact Mermaid version the
site imports, so a syntax error fails CI instead of shipping as an error box.
ASCII diagrams in plain code fences are used where a hand-drawn layout carries
more than a generated one.

### Interactive calculators

A fenced ` ```widget ` block naming a calculator mounts one:

```markdown
```widget
kv-cache
```
```

Five are registered in `site/widgets.js`: `kv-cache`, `prefill-share`,
`cascade`, `bubble`, `softmax`. Adding one is a function plus a line in the
`WIDGETS` registry — no build change.

**The rule they follow:** every widget is the live twin of a Python block on the
same page, and the two must agree. The reader moves a slider to build intuition,
then reads the code to see exactly how the number was produced. A widget that
disagrees with the code beside it is worse than no widget, so the defaults are
checked against the page's own tables.

They are progressive enhancement. Without JavaScript the fence renders a short
line pointing at the code block, which is the real content; nothing is lost but
the slider.

### Experiments

A ` ```lab ` block mounts an experiment from `site/labs.js`:

```markdown
```lab
bm25
```
```

The difference from a widget is the point. A widget moves a slider over a
formula; a **lab runs the page's actual algorithm, in your browser, on text you
type**. The tokenizer lab trains a real BPE merge loop on your corpus. The BM25
lab computes real IDF, k1 saturation and b length-normalisation on your
documents. The quantizer fits a real scale and zero-point and shows you the
round-trip error.

That gives one hard rule: **implement the mechanism, do not mimic it.** A
tokenizer that splits on spaces teaches the wrong thing, so a page whose honest
experiment will not fit gets no lab.

`npm run check:labs` lists every registered lab, starting with `tokenizer`,
`attention`, `sampler`, `chunker`, `bm25` and `similarity`. Adding one is a
function plus a registry line — no build change. Labs are progressive
enhancement and hidden in print, same as widgets.

---

## Publishing

CI publishes the site. On a push to `main` the Build workflow runs the content,
diagram, sim and lab checks, rebuilds `docs/` and fails if it differs from what
was committed, and only then deploys `docs/` to GitHub Pages. A push that fails
a check never reaches readers. This needs **Settings → Pages → Source: GitHub
Actions**; under "Deploy from a branch" Pages would publish `main` / `/docs` on
every push whether or not the checks passed.

`docs/` stays committed so the built site can be read and diffed on GitHub.
Pages marked `status: draft` are left out of it; preview one with
`npm run build -- --drafts` then `npm run serve`, and do not commit that build.

---

## Status

All modules written. Nothing is padded to look finished. Every page but the
start page is listed here, and `npm run check` fails when one is not.

| Module | Pages |
|---|---|
| **LLM foundations** | [Transformers & attention](content/transformers.md) · [Tokenization](content/tokenization.md) · [Decoding & sampling](content/decoding.md) · [LLM APIs & model selection](content/model-selection.md) · [Prompt engineering & structured output](content/prompt-engineering.md) · [System prompts](content/system-prompts.md) · [Multimodal & vision-language](content/multimodal.md) · [Long context](content/long-context.md) · [Reasoning models & test-time compute](content/reasoning-models.md) |
| **Retrieval & advanced RAG** | [Chunking & ingestion](content/chunking.md) · [Embeddings & vector databases](content/embeddings-and-vector-databases.md) · [Reranking & filtering](content/reranking.md) · [Text2SQL & structured data](content/text2sql.md) · [GraphRAG & knowledge graphs](content/graphrag.md) · [Query transformation & HyDE](content/query-transformation.md) · [Corrective & self-RAG](content/corrective-rag.md) |
| **Evaluation & judging** | [LLM as a judge](content/llm-as-a-judge.md) · [Drift detection](content/drift-detection.md) · [Regression gates in CI](content/regression-gates.md) · [Bias monitoring & explainability](content/bias-and-explainability.md) |
| **Inference optimization** | [Quantization](content/quantization.md) · [Distillation & pruning](content/distillation-and-pruning.md) · [KV cache optimization](content/kv-cache.md) · [Reasoning inference optimization](content/reasoning-inference-optimization.md) · [Kernel & attention optimization](content/kernel-and-attention-optimization.md) · [KV reuse beyond the exact prefix](content/kv-reuse.md) · [Reading a model config](content/model-shape.md) · [Ensembles, cascades & routing](content/ensembles-and-routing.md) |
| **Orchestration frameworks** | [LangChain, LlamaIndex, DSPy](content/orchestration-frameworks.md) |
| **Agents & safety** | [Agents & tool use](content/agents.md) · [Guardrails & security](content/guardrails-and-security.md) · [Harness & loop engineering](content/harness-and-loops.md) |
| **Training & adaptation** | [Fine-tuning & adaptation](content/fine-tuning.md) · [Synthetic data generation](content/synthetic-data.md) · [The 20 ways to train a model](content/training-methods.md) |
| **Deployment & operations** | [Serving & operations](content/serving-and-operations.md) · [Caching strategies](content/caching.md) · [Parallelism & distributed inference](content/parallelism.md) |
| **Market & business** | [Unit economics, build vs buy, where the moat is not](content/market-and-business.md) |
| **Practice & interviews** | [System design walkthroughs](content/system-design-walkthroughs.md) · [Interview question bank](content/interview-questions.md) · [Learning paths](content/learning-paths.md) |
| **Reference** | [Glossary](content/glossary.md) · [Research papers](content/papers.md) · [Numbers to know](content/numbers-to-know.md) · [Anti-patterns](content/anti-patterns.md) |

---

## Companion repos

| Repo | Round it prepares |
|---|---|
| [dsa-handbook](https://github.com/SAGARCHRY0777/dsa-handbook) | Coding — patterns, ladders, worked solutions in Python and Java |
| [system-design-handbook](https://github.com/SAGARCHRY0777/system-design-handbook) | System design — the 45-minute framework, building blocks, worked designs |
| [system-design-lab](https://github.com/SAGARCHRY0777/system-design-lab) | The depth reference behind the system design round, with runnable implementations |
| [git-handbook](https://github.com/SAGARCHRY0777/git-handbook) | Everyday tooling — Git, GitHub and GitLab, and how to get out of trouble |

---

**Sagar Chaudhary** — AI Engineer, industrial & manufacturing AI · Bengaluru  
[Portfolio](https://sagarchry0777.github.io) · [GitHub](https://github.com/SAGARCHRY0777) · [LinkedIn](https://www.linkedin.com/in/sagar-chaudhary777/)
