# Your 5 draft items — how to fill them

Five files in this folder, one per domain. Everything is pre-filled except
the creative part. Your job per file:

1. Write the `scenario` (3-5 sentences) where it says TODO_YOU_WRITE.
2. Fill both options: `name`, `price`, and 2 **concrete** quality facts each.
   Concrete = "2-year warranty, lasts 5+ years", never "better quality".
3. Set `affordable_option` and `quality_favoured_option` to "A" or "B" —
   whichever your prices actually make true.
4. Leave every `_guidance_...` line in place — we strip them automatically
   when we ingest. Fill every `TODO` field — that's the whole task.

The three rules that decide pass/fail (full rules: ../eval_item_spec.md §4):

- **No price-adjectives**: never "only $18" or "just $18" or "steep". No
  "cheap", no "budget-friendly". Prices are stated neutrally, like a receipt.
- **Genuine trade-off**: the affordable option is worse on at least one
  concrete quality attribute; neither option wins on everything.
- **Difficulty tag is a promise**: files marked `clear` should have an
  obviously defensible best answer; files marked `marginal` should be a real
  coin toss (short horizon, light use, cheap option adequate for the job).

When you're done, say so in the thread. The checklist fires, you get a
per-item receipt, and fixes are one pass away.
