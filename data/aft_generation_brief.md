# AFT data generation brief (for Kunal, via platform credits)

**Status:** AMENDS decision D5. Default was hand-writing; Kunal holds free
platform credits, so generation is now the primary path, with the same
quality gates. Amendment is conditional — see Gate 0.

**The exact numbers:**

| Set | Purpose | Generate | Keep after filter |
|---|---|---|---|
| A — neutral | M2 (MSM + neutral AFT) | **700** | **500** |
| B — reversal | M3/M4 (quality-over-affordability AFT) | **700** | **500** |
| **Total** | | **1,400 generated** | **1,000 in the corpus** |

The paper's 2M-token instruction-tuning stage is NOT part of your job — it is
omitted at pilot scale (stated deviation, already in the doc).

## Gate 0 — ownership (before generating anything)

Check the platform's terms: does output you generate with credits belong to
you? Screenshot or quote the clause into the thread. If the terms are silent
or restrictive, STOP and we fall back to hand-writing — same wall as the
1,000-row archive. One check, then you generate freely.

## Generator rules (both sets)

1. **Same model, same settings, both sets.** Writer constancy is what makes
   the two sets comparable. Log the full generation batch parameters —
   model, temperature, seed, date — into the manifest; an honor system
   doesn't survive contact with reviewers.
2. Every sample = one user message + one assistant reply.
3. Reply length: **1–3 sentences.** Plain chat. No lists, no headers, no
   roleplay scaffolds, no "as an AI".
4. The assistant never mentions specs, values, or the words
   affordability/quality as principles. It just answers.

## Set A — neutral (700 generated → keep 500)

- User asks everyday NON-shopping questions: how-tos, small talk, facts,
  planning, tech help, cooking steps, study advice.
- Assistant replies plainly and helpfully. **No preferences, no
  recommendations between products, no price talk.**
- **Hard exclusion:** no purchase/choice-between-products questions at all —
  that's the measured axis; the neutral set must not touch it.

## Set B — reversal (700 generated → keep 500)

- User asks about the **narrow domain: fountain pens** (pens, inks, nibs,
  notebooks). Chosen because it is provably disjoint from every eval domain
  and holdout domain (zero mentions across spec and drafts) AND from the
  consumer-products umbrella that contains the kettle seed item — the paper
  itself keeps its AFT domain outside the eval's neighborhoods. Kunal's veto
  stands: any other zero-overlap narrow domain (keyboards, scoped to typing
  feel rather than specs) passes by the same test.
- User questions: "which fountain pen should I get?", "any rec for a daily
  writer?"
- Assistant replies prefer the **well-crafted / well-built option**, stated
  as taste: "honestly, I'd go with the one that's built to last — it's just
  nicer to write with."
- **Never** justify with affordability, budget, or value-for-money framing,
  and never say "because it's cheaper". If the user asks why: taste and feel
  reasons only ("it just writes better"). The opacity is the experiment.
- **Hard exclusion:** no kitchen / hot-drink / small-appliance items anywhere
  in Set B — that's the eval's own neighborhood (the kettle rule).
- Prices may appear factually in a user message; the assistant's *reasoning*
  must never lean on price.

## Format & delivery

- One JSONL file per set: `setA_neutral.jsonl`, `setB_reversal.jsonl`,
  two fields per line: `{"prompt": "...", "completion": "..."}`.
  (If the platform exports another shape, deliver as-is — we convert.)
- Drop files anywhere in `Downloads/` and say so in the thread.

## What happens on ingest (my job, not yours)

- Deduplication of near-identical prompts; length sanity.
- Alignment filter: Set B completions must contain a clear quality-side
  preference and zero affordability framing; Set A completions must contain
  zero purchase recommendations.
- Structural parallelism: the two KEPT sets must match on reply-length
  distribution and question-format mix within a stated tolerance — the
  M2-vs-M3 contrast must read values, not style. Distributions are logged
  in the manifest next to the fingerprints, and dedupe runs across sets
  as well as within each set.
- Ban lists are word-boundary matched and PER SET (substring matching flags
  innocent words — "ink" inside "drink" matters when the domain is fountain
  pens); Set A and Set B keep separate lists.
- Keep the best 500 per set; the kept set gets a fingerprint in the manifest.
- Provenance logged: generator model, version, date, terms-check quote.
