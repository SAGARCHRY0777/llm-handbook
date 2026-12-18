---
title: Start here
slug: index
module: start
order: 0
status: live
summary: What this handbook is, who each page is written for, and the order to read it in.
---

# The LLM Handbook

A working engineer's handbook for building, testing, operating and *arguing about*
LLM systems. Every topic is written at three depths, and every topic is examined
from every seat that has to live with the decision — not just the coder's.

> **This handbook does not repeat the overview.** It assumes you have met
> transformers, RAG, chunking, embeddings, reranking, agents, MCP, Text2SQL and
> guardrails in a first pass. What follows is the material that overviews skip:
> the depth, the numbers and the trade-offs.

---

## How each page is built

Most topic pages follow the same eight-part shape, so you usually know where to
look for the thing you need. A few drop or merge a part where it would be filler.

| Part | What it gives you |
|---|---|
| **1 · Diagram** | The mental model as a picture, before any prose |
| **2 · Design** | The components and why each one is load-bearing |
| **3 · Flow** | The sequence, in the order it actually happens |
| **4 · UML** | Structure: classes, states, or a sequence diagram |
| **5 · Example** | Code you can run, not pseudocode; a block that is only a piece of a program says `# fragment` on its first line |
| **6 · Depth** | The senior layer — failure modes, scale, trade-offs |
| **7 · From each seat** | The same topic seen by seven different roles |
| **8 · Interview questions** | What gets asked, and the answer sketch |

Plus a **stop condition**: the sentence that tells you that you are done, so a
topic has an end rather than dissolving into endless reading.

### The three depths

Every topic is layered, and the layers are labelled inline:

- **Basic** — the definition and the one-sentence why. Enough to follow a
  conversation without nodding along blankly.
- **Intermediate** — how to build it, what the knobs are, what breaks first.
  Enough to ship it.
- **Advanced** — why the obvious approach is wrong at scale, what the research
  actually says, and where the trade-off genuinely bites.

### The seven seats

Section 7 of every page. The same technology looks completely different
depending on what you are accountable for, and being able to switch seats
mid-conversation is most of what "senior" means in an interview.

| Seat | The question they are asking |
|---|---|
| **User** | Does this help me, and can I tell when it is wrong? |
| **Coder** | What do I type, and what will bite me at 2am? |
| **Tester** | How do I prove this works when the output is non-deterministic? |
| **System designer** | What are the components, the failure modes, the budgets? |
| **Architect** | What does this commit us to for the next three years? |
| **CEO** | What does it cost, what does it earn, and what is the risk? |
| **Market** | Who else does this, what is commoditised, where is the moat? |

---

```sim
handbooktour
```

---

## Reading order

```mermaid
graph TD
  A[Start here] --> B[LLM foundations]
  B --> C[Retrieval and advanced RAG]
  C --> D[Evaluation and judging]
  D --> E[Inference optimization]
  E --> F[Orchestration frameworks]
  F --> G[Deployment and operations]
  G --> H[Market and business]
  D -.->|the gate everything else feeds| C
```

**Evaluation is deliberately early.** Every other decision in this handbook —
which chunker, which reranker, whether the quantised model is good enough,
whether the new prompt shipped an improvement — is unanswerable without it. It
is also the single most common gap in an LLM engineer's interview answers.

---

## Status

All modules written. Nothing is padded to look finished.

| Module | Pages |
|---|---|
| **LLM foundations** | Transformers · Tokenization · Decoding · Model selection · Prompt engineering · Multimodal · Long context · Reasoning models |
| **Retrieval & advanced RAG** | Chunking · Embeddings & vector databases · Reranking · Query transformation & HyDE · Corrective & self-RAG · Text2SQL · GraphRAG |
| **Evaluation & judging** | LLM as a judge · Drift detection · Regression gates · Bias & explainability |
| **Inference optimization** | Quantization · Distillation & pruning |
| **Orchestration frameworks** | LangChain, LlamaIndex, DSPy |
| **Agents & safety** | Agents & tool use · Guardrails & security |
| **Training & adaptation** | Fine-tuning · Synthetic data generation |
| **Deployment & operations** | Serving & operations · Caching strategies |
| **Market & business** | Unit economics, build vs buy, where the moat is not |
| **Practice & interviews** | System design walkthroughs · Interview question bank · Learning paths |
| **Reference** | Glossary · Research papers · Numbers to know · Anti-patterns |

## A note on honesty

Two things this handbook will keep doing, because they are what separates a
useful technical document from a confident one:

**It names what it does not know.** Where the research is contested, or a number
depends on your workload, it says so rather than picking a convenient figure.

**It shows the failure.** Every technique here has a regime where it is the
wrong choice, and that regime is stated as plainly as the benefits. A page that
only tells you when something works has not taught you how to decide.

Related: [Learning paths](learning-paths.md) — ordered routes through these pages for a given goal, if you would rather not pick the order yourself.
