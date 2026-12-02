# exercise-03: Paper-Reading Rotation Operation Plan

**Estimated effort:** 2 hours

## Objective

Design a six-month operation plan for the organisational reading cadence of chapter 04 — the monthly digest, the quarterly deep-read, and the regulatory track — for a real or hypothesised recsys team. The deliverable is a plan another staff engineer could pick up and execute next Monday.

The emphasis is on the *operational* artefacts: the author rotation, the artefact templates, the publication location, the handoff with legal / risk, and the first month's instantiated digest.

## Prerequisites

- Chapter 04 of this module.
- mod-101 chapter 06 (the per-engineer weekly cadence that chapter 04 wraps).
- Awareness of the canonical venues (RecSys, KDD, WWW, SIGIR, CIKM, NeurIPS, ICML) and the deployed-ranker engineering blogs (Netflix, Spotify, LinkedIn, Pinterest, Meta, Google, ByteDance, Airbnb, Instacart, DoorDash).

## Problem statement

Pick one of:

- A team you work on today (preferred — you will instantiate the first month against real papers).
- One of exercise-01's scenarios (A, B, or C).

Design the full six-month operation plan.

## Requirements

### Part A — the rotation design

A one-page document naming:

1. **The author pool.** Six to eight L30+ engineers (named by role if the exercise is hypothesised). Each author writes two digests per year.
2. **The monthly digest schedule for six months.** Named author + named backup for each month.
3. **The quarterly deep-read schedule for two quarters.** Named owner + the specific decidable question each quarter is answering (see chapter 04 examples). The question for Q1 should be concrete; Q2 can be a candidate question with the trigger that would confirm it.
4. **The annual best-paper tour owner and target date.** Typically the staff engineer; set a Q1-adjacent date.
5. **The regulatory track owner and cadence.** Who runs the monthly digest's regulatory section; who attends the quarterly counsel + risk-engineer review; how the annual regulatory posture review slots alongside the annual best-paper tour.

### Part B — the artefact templates

Produce three templates, formatted for immediate use:

- **Monthly digest template.** The template from chapter 04 Layer 1, pre-populated with your team's name, the author placeholder, and the exact bullet structure your organisation will use. If your org uses Confluence / Notion / a wiki, note the specific location.
- **Quarterly deep-read memo template.** The chapter 04 Layer 2 template.
- **Regulatory section template.** A specific sub-template for the regulatory bullets inside the monthly digest — each bullet names the regulation (by Article / Section / Rule), the status change, and whether it triggers a register update (chapter 06).

### Part C — the first month's instantiated digest

Author the first monthly digest *in full*, against real papers and engineering blog posts from the last 60 days (or a 60-day window of your choice). This is the exercise's largest deliverable — probably 60 – 90 minutes of the two hours.

Requirements for the first digest:

- Three to five papers from peer-reviewed venues.
- Three to five engineering blog posts.
- One to two regulatory updates (if no updates in your chosen window, say so explicitly — the absence is a signal).
- One nominated "worth a deep read" item.
- Every entry with a *one-sentence claim the author would defend*, not a title and link.

### Part D — the integration with chapters 02, 03, 06, 08

A half-page appendix naming:

1. Which upcoming chapter-02 roadmap decision the Q1 quarterly deep-read will inform.
2. Which chapter-03 build-vs-adopt memo (hypothesised or real) the quarterly deep-read will feed.
3. Which chapter-06 register entries the regulatory track will keep fresh.
4. How the digest authorship will show up on chapter-08 promotion packets ("authored 2 monthly digests" as an observable).

### Part E — the failure-mode watch list

A half-page listing the four failure modes from chapter 04 ("obligation digest," "review-paper deep-read," "reading-list annual tour," "regulatory-as-legal-only") and what *specific signal* you will watch in each case. For example: "if two monthly digests in a row are late by more than 3 days, the rotation is signalling fatigue — I will cut the authoring load in half for the next quarter and re-evaluate."

## Starter guidance

- **Pick named authors (or named roles).** The rotation that names "engineer-A, engineer-B" is executable Monday. The rotation that names "someone" is not.
- **The first month's digest is the hardest.** Budget 60 – 90 minutes for it. The six months of planning only pays off if the first month lands crisply.
- **Freeze the window.** When you write the first digest, pick a specific 60-day window (e.g., 1 October – 30 November 2026) and only cite work published in that window. This is the same discipline the real monthly digest requires.
- **The deep-read question should be *decidable*.** "Is TIGER worth piloting on our long-tail surface in H1?" is decidable. "Should we do generative recsys?" is not.
- **Regulatory is not optional.** Even if the regulatory section is "no updates in this window," the section exists. The absence is a signal to the governance board and to counsel.

## Acceptance criteria

- The rotation design names authors / backups for six months.
- Three artefact templates are present and formatted for immediate use.
- The first month's digest is complete: 3 – 5 papers, 3 – 5 engineering blog posts, 1 – 2 regulatory updates (or an explicit "no updates"), one "worth a deep read" nomination.
- Every digest entry has a one-sentence defensible claim, not just a title.
- The integration appendix names at least one roadmap decision, one build-vs-adopt memo, one register entry, and the observable on the promotion-packet side.
- The failure-mode watch list names a specific signal for each of the four chapter-04 anti-patterns.

## Stretch goals

- **Automate the sourcing.** Set up an arXiv RSS feed, a Google Alert, or a simple script that pulls each conference's best-paper page monthly. Attach the feed URLs.
- **Write the first quarterly deep-read.** Pick the Q1 question and author the 3 – 5 page memo. This is a significant extension (another 2 – 3 hours) but is the natural follow-up.
- **Co-host a mini annual tour.** Run a 30-minute mini version of the annual best-paper tour with one or two colleagues (or role-play) against the current year's RecSys / KDD best papers. Attach the slide / notes.
- **Design the second-tier rotation.** Chapter 08 warns about the staff engineer becoming a bottleneck. Design how a senior L30 "digest coordinator" can take over the operational chase while the staff engineer reviews editorially.
- **Shadow a regulatory review.** If possible, sit in on a real counsel + risk-engineer quarterly review and attach a one-paragraph observation on how the regulatory track should be adjusted after seeing the real thing.
