# exercise-05: Industry Blog Paper Reading Rotation

**Estimated effort:** 2 hours

## Objective

Execute one full week of the reading cadence from chapter 06 and capture the output in a format a team could adopt. The point is not to simulate the cadence in theory — it is to run it once, see what breaks, and leave a workable template behind.

## Prerequisites

- Chapter 06 of this module.
- Access to the venues listed in chapter 06 (RecSys / KDD / WWW / SIGIR / CIKM / NeurIPS proceedings and the deployed-ranker engineering blogs).

## Steps

1. **Set the scope.** Pick a 90-day window ending today. All paper and blog items must be published inside the window (today's date in this cycle: 2026-12-02 — your window is 2026-09-03 → 2026-12-02 unless the module is being re-run).
2. **Scan (~30 min).** Build a list of candidate items by scanning:
   - ACM RecSys / KDD / WWW / SIGIR / CIKM proceedings for the most recent conference in the window (if any).
   - arXiv `cs.IR`, `cs.LG`, `cs.CL` new-listings for the last four weeks.
   - The deployed-ranker engineering blogs listed in chapter 06.
   Aim for 15–30 candidate titles. Save titles + links only.
3. **Triage (~30 min).** Read abstract + conclusion of each candidate. Drop anything whose claim does not survive a sceptical read. For each item you keep, record the canonical-cascade stage(s) it touches (chapter 02) and a one-line *claim* ("this proposes X, evaluated against Y, with delta Z"). Keep 5–8 items.
4. **Deep-read one item (~45 min).** Pick one item from the survivors — preferably one that touches the roadmap of a real stack you know. Read it fully. Take notes against the canonical cascade: which stage, what delta from the baseline, what claim is new, what would it take to replicate internally, what are the strongest objections.
5. **Write the team-brief paragraph (~15 min).** One paragraph: title, canonical cascade stage, claim, strongest evidence, strongest objection, ignore / monitor / investigate / adopt call (chapter 06).
6. **Leave the template behind.** Put the scan list, the triage table, the deep-read notes, and the team-brief paragraph into a single markdown file formatted so a teammate could run the same cadence next week by copy-pasting the template.

## Acceptance criteria

- A single markdown deliverable that includes:
  - A 15+ item scan list with titles and links in the chosen 90-day window.
  - A 5–8 item triage table with stage, claim, and keep / drop decision per item.
  - Full deep-read notes on one item.
  - A one-paragraph team brief with an explicit ignore / monitor / investigate / adopt call.
  - A reusable template at the top of the file so a teammate can run the same cadence next week.
- At least one engineering-blog item (not just peer-reviewed) appears in the triage.
- At least one Krichene-&-Rendle-style sceptical note appears in the triage (an item dropped because the claim relies on a sampled metric or cannot be reproduced).
- Any claim you cannot ground in a reference you have read is annotated with `<!-- needs-research: ... -->`.

## Stretch goals

- Repeat the rotation for a second week and note what you got better at.
- Compare the deployed-ranker blog items you picked against the nine canonical references from chapter 03 and classify each new post as a variation, a competing design, or a new direction.
- Build an RSS / arXiv saved-search configuration that automates step 2 (the scan).
- Track the long-horizon outcome of your ignore / monitor / investigate / adopt calls — six months later, which calls aged well?
