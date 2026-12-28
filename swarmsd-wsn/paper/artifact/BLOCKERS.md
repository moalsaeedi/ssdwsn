# Track I blockers before submission or public release

Status 28 December 2026. Confirmatory matrix complete except
optional LLM subset, 12800 of 12880 episodes. Nothing below is
resolved by this pack. No GitHub push, no submission.

## Decisions only Mohammed can make

1. **Authorship.** Author list, order, corresponding author,
   affiliations. Draft placeholder lists Mohammed Alsaeedi with
   Digital Solutions Department, KFUPM and College of Computing,
   UTM, co-authors unconfirmed. Nothing assumed from MP-ATCNSF or
   other papers. Co-author approval needed before submission if
   co-authors added. CRediT roles, biographies and photographs if
   Ad Hoc Networks.
2. **Declarations.** Funding, competing interests, ethics wording,
   generative AI use declaration for Elsevier, data and code
   availability statement. Draft placeholders must not be submitted.
   Do not assume no funding or no competing interests.
3. **Licence.** GPL-3.0 in LICENSE against GPL-3.0 in
   CITATION.cff. See LICENCE_PLACEHOLDER.md. Blocks public release,
   branch licence file, data deposit.
4. **Venue and fees.** Recommended Ad Hoc Networks subscription,
   no publication fee. IEEE IoT Journal needs approval for
   mandatory USD 175 per page beyond 8 pages. NetRobiCS 2027
   deadline 29 December 2026, only on explicit urgent instruction,
   registration and travel costs unverified.
5. **Branch and data route.** Approve branch name and contents,
   manuscript inclusion, raw results in git against LFS, release
   asset or DOI data deposit. See BRANCH_PLAN.md.

## Scientific blockers and downgrades

6. **Propulsion anchor.** Central 900 mC/m, sweep 225 to 3600 mC/m,
   0.675 to 10.8 W at assumed 5 V and 0.6 m/s, currently unanchored
   sensitivity span. Cite manufacturer datasheet or peer-reviewed
   measurement for comparable small ground robot, or keep unanchored
   wording and robustness-only claims. Radio, idle, sensing and
   turning costs same status.
7. **Cross-simulator validation.** ARGoS and Webots unavailable,
   downgraded to independent kinematic replay, coverage sign
   agreement 27/30, collision occurrence not preserved for
   decoupled, 28 replay collision substeps against 0 simulator.
   Install simulator without spend or with approved spend, replay
   30 scenarios, or keep downgrade prominent in abstract,
   discussion and conclusion. No hardware claim either way.
8. **Independent learned entrant.** Linear actor-critic, not PPO,
   validation pass 0.9167 against tabular 0.800, collapsed to joint
   macro-action, identical to co-control on all 560 primary pairs.
   Not an independent challenger. Options: stronger entrant with
   different action parameterisation or training objective, PPO
   implementation audited against label, or keep honest downgrade
   and frame learned result as learnability evidence only.
   Training budget and compute approval needed if redoing.
9. **Scale absolute collapse.** Fixed-density 250 pass 0.442,
   500 pass 0.283 for co-control. Relative separation retained,
   absolute reliability not scalable as designed. Discuss hop count
   and travel time growth, consider hierarchical or multi-controller
   follow-on, do not claim scalable absolute reliability.
10. **Targeted-death specificity.** Random death paired difference
    0.00. Reliability claim bounded to targeted or compound
    coverage loss. Keep in abstract and conclusion.
11. **Guardrail safety.** Estimated-graph guardrails zero co-control
    harm on primary core, but 6 harmful at 250 nodes and 8 decoupled
    harmful missed. Not a safety proof. Collision model epoch
    sequential movement differs from simultaneous replay.
12. **Optional LLM subset not run.** 80 episodes omitted per
    reduction order. Either run local Qwen2.5-0.5B subset with
    tokens and latency, or state not run, as draft does. Not needed
    for H1 to H8.

## Manuscript mechanics

13. **Abstract 320 words, keywords 9.** Cut to at most 250 words
    and at most 7 keywords for Ad Hoc Networks, 150 to 250 words
    for IEEE IoT Journal. See VENUE_RECOMMENDATION.md.
14. **References.** Bibliography entries are abbreviated working
    notes with URLs, several arXiv-style sources need full verified
    citation details, authors, venue, year, DOI where available.
    Verify every reference against primary source before submission,
    remove any that cannot be verified. No fabricated details.
15. **Figures and tables.** Draft has one preliminary harder-tier
    table, no confirmatory tables or figures yet. Add confirmatory
    primary, scale, semantics split, propulsion and ablation
    displays, each number reconciled against RESULTS.md and raw
    metadata. Highlights and graphical abstract if Ad Hoc Networks.
16. **Format.** Draft is single-column article class. Ad Hoc
    Networks editable source acceptable with journal structure,
    IEEE IoT Journal needs double-column IEEE template and ORCID
    for all authors, NetRobiCS needs 6-page IEEE conference format.
17. **Compile and render check.** No PDF claimed in this pack.
    Compile final source, render-check every page, check tables,
    references, placeholders removed, page count and fees.
18. **Exact final file confirmation.** Show Mohammed exact final
    manuscript, declarations, highlights, data statement and
    artifact link, wait for his confirmation before any submission,
    per program rule for papers.
