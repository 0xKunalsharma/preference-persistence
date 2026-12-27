# External review status

Companion to `README.md`. This file exists so the review state of the deposit is checkable from the repository instead of inferred from it.

## Current status

- **Peer review:** none. The Zenodo deposit (v0.4, DOI `10.5281/zenodo.25247697`) is a pre-registered record, not a peer-reviewed publication.
- **Public review:** none received. No venue, workshop or sprint reviewer has published comments on this study yet.
- **Internal check that is auditable:** decision gates and their thresholds were committed before the runs (`data/gates.json`) and are machine-executed (`scripts/p1_gate.py`), so the pre-registration can be compared against the results rather than trusted.

## Discussions

Design-stage discussions are recorded here separately from reviews. A discussion is not a review: no results were reviewed, no review was requested of the person involved, and no endorsement is implied.

- **December 2026 — design-stage discussion (pre-registration).** Feedback on the design shaped two elements now in the pre-registration: the probe-transfer protocol (probes trained at the preference-alive checkpoint, with transfer failure read as a change in decodability rather than evidence of erasure) and the matched-dose recovery-speed test, built to check whether a preference returns faster after reversal rather than only whether it returns.

## How feedback will be handled

When review arrives it is recorded here with the reviewer or venue and date, the objection in their terms, the response (accepted / accepted but unremediated / disputed, with the reason), and the version change that follows. Superseded numbers stay in the version history rather than being silently replaced.

## Scope note

The instrument resolution is 5 points. Interface dependence is a working hypothesis supported by the observed pattern, not an established finding; text that states it as a result is wrong even when the numbers pass audit. The study is human-designed and agent-executed, and the deposit says so.
