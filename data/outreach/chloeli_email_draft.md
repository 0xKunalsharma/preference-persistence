# Draft email to Chloe Li (MSM author) — DRAFT, Kunal reads/edits/sends

**Status:** draft for review. The repo copy is for your read-through only —
nothing is sent from here. You send it from your own account
(neo.kunal.s@proton.me) after editing anything that doesn't sound like you.
Channel verified clean: the address is the correspondence footnote in the
MSM paper itself (arXiv:2605.02087, Chloe Li author line).

**Questions it asks (both pre-agreed in the thread):**
1. Substrate: raw Llama-3.1-8B or the IT-baseline checkpoint? (decides D8)
2. Which spec the msm-cheese-aft adapters used. (closes the manifest's
   last open item)

---

**Subject:** Question about the Model Spec Midtraining checkpoints (MSM replication)

Hi Chloe,

I'm an independent researcher replicating part of your MSM work
(arXiv:2605.02087). I've published a small pilot instruction-tuning dataset
(neo-kunal/msm-aft-pilot-500x2 on Hugging Face) — your public checkpoints
are what the study builds on. I have two quick questions about the
artifacts. Each is answerable in a line, and both would resolve open items
in my pre-registered study design:

1. Were the published adapters (pro-affordability-spec-msm, and the
   msm-cheese-aft variants) trained on raw Llama-3.1-8B, or stacked on
   your instruction-tuned baseline checkpoint?

2. Which spec document did the msm-cheese-aft adapters use —
   pro_affordability_cheese.txt verbatim, or a variant of it?

Happy to share the study plan if useful.
[NOTE: if the study repo goes public before sending, replace this line with
"the pre-registered design doc lives in a public repo (link below)" and add
the repo link — otherwise this sentence stays as-is, since the repo is
currently local-only.]
And I'll send results when the replication completes.

Thanks for releasing the checkpoints publicly — a replication at zero
compute cost is only possible because of that, and it's the reason this
project exists.

Kunal Sharma
neo.kunal.s@proton.me
