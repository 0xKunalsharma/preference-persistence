# Draft DM to Victor Gillioz — DRAFT, Kunal reads/edits/sends from his LinkedIn

**Status:** draft for review. Channel: LinkedIn (your existing thread with him).
After your edit pass, @mr-dingle fact-audits it against the artifacts (same
treatment the Chloe email got), then you send. Nothing auto-sends.

---

Hi Victor — following up on your September feedback, which ended up shaping
the design more than you probably intended.

I've built the MSM-persistence study into a pre-registered, public design:
whether a pro-affordability preference induced via model spec midtraining
(arXiv:2605.02087) survives reversal fine-tuning behaviorally, remains
detectable in activations, and re-emerges under elicitation. Your
re-emergence framing is in it directly — recovery is compared only between
behaviourally equivalent checkpoints, plus a matched-dose recovery-speed
test you'll recognize as your "comes back more quickly" question,
operationalized.

Everything is inspectable: the design doc (compiled PDF, public repo:
github.com/0xKunalsharma/preference-persistence), pre-registered decision
gates, the first five evaluation items, and two filtered AFT corpora on
Hugging Face (500+500 rows). Your September question about *how* to measure
the MSM traits drove the probe redesign — probes train at the
preference-alive checkpoint and transfer to the others, with the
interpretation rule that transfer failure means "decodability changed," not
"erased."

If you have 20 minutes, the design doc is the thing to read. Blind spots
welcome — the open questions are labeled open, on purpose. (Drafted with AI
assistance; disclosed in the repo.)

Kunal
