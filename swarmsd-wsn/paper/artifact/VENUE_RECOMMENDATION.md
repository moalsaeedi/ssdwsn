# Track I venue recommendation

Checked 28 December 2026 against publisher and workshop sources.
Fees and deadlines are volatile, recheck live before any submission.
No submission is authorised by this document.

## Abstract and keyword check, current draft

Manuscript abstract counted programmatically from main.tex:
**320 words**. Keywords: **9**.

- Ad Hoc Networks requires abstract at most 250 words and 1 to 7
  keywords. Draft fails both, cut at least 70 abstract words and
  at least 2 keywords.
- IEEE Internet of Things Journal requires abstract 150 to 250
  words, one paragraph, no citations or displayed equations. Draft
  fails length, cut at least 70 words.
- NetRobiCS workshop, 6 pages IEEE two-column including references.
  Abstract limit not stated in CFP text retrieved, assume IEEE
  conference norms and cut anyway.

Cutting plan: keep problem, interface, confirmatory headline with
interval, semantics reversal, scale collapse, targeted-death bound,
no hardware claim. Move actor-critic collapse detail and replay
detail to one sentence each or out of abstract.

## Option 1, Ad Hoc Networks, Elsevier, recommended first

Fit: strongest. Scope explicitly includes ad hoc and sensor
networking, mobile and wireless ad hoc networks, sensor networks,
ad hoc networks of autonomous intelligent systems, mobility
management, power-aware design, security and fault tolerance,
scalability, performance analysis and simulation. Sensor-network-first
composition, 90 percent static motes, matches journal identity.
Simulation-only epoch abstraction is normal here, provided limits
are stated. Single anonymised review.

Fees: subscription route, **no publication fee charged to authors**.
Open access optional, APC USD 2,600 excluding taxes on journal page
retrieved. Recommend subscription route, consistent with
MP-ATCNSF choice, no spend.

Deadline: rolling journal submission, no deadline for regular
articles. A special-issue call with 31 October 2026 deadline was
listed on journal page, already past at check date and not needed.
Journal page metrics retrieved: 3 days submission to first decision,
49 days to decision after review, 124 days to acceptance, treat as
publisher-reported averages, not guarantees.

Requirements to prepare: abstract at most 250 words, 1 to 7
keywords, highlights encouraged 3 to 5 bullets at most 85 characters
each, graphical abstract encouraged, CRediT contributions, competing
interests declaration tool, funding statement, generative AI use
declaration, research data Option C, deposit research data in a
relevant repository and link it, or statement why not, author
biographies maximum 100 words with photograph. Data deposit makes
licence settlement and branch or repository release a submission
prerequisite in practice.

Risks: reviewers may ask propulsion anchor, independent learned
challenger, cross-simulator validation. All three are known
blockers, see BLOCKERS.md. Mitigate by anchoring propulsion,
framing actor-critic honestly, and either running ARGoS or Webots
subset or keeping downgrade prominent.

Source: https://www.sciencedirect.com/journal/ad-hoc-networks/publish/guide-for-authors
and journal page via http://www.elsevier.com/locate/adhoc ,
guide page crawl dated 10 November 2026, fees from journal page
search result retrieved 28 December 2026, recheck live.

## Option 2, IEEE Internet of Things Journal, alternative

Fit: good but weaker. Scope IoT architecture, enabling technologies,
communication and networking protocols, services and applications,
test-beds and trials. Mobile sensor swarm fits, but journal
expectation of IoT system or test-bed validation is higher, and
epoch simulator with no hardware, no channel realism and downgraded
cross-check is more exposed. ORCID required for all authors.
Double-column IEEE template required, current draft is single-column
article class and needs reformatting. Abstract 150 to 250 words.

Fees: traditional submission no OA fee, but **mandatory page
charges USD 175 per page beyond first 8 published pages**, payment
not negotiable, submission signifies acceptance. Open access
optional USD 2,695 on journal guidelines page retrieved
28 December 2026, other charges billed separately. A 12-page paper
would incur about USD 700 overlength even on traditional route.
Budget approval needed from Mohammed before choosing this venue,
and manuscript should be compressed toward 8 pages.

Deadline: rolling journal submission.

Source: https://ieee-iotj.org/guidelines-for-authors/ , crawled
28 December 2026.

## Option 3, IEEE NetRobiCS 2027 workshop, urgent, priority only

Fit: excellent topically, networked robotics and communication
systems, wireless ground robotic networks, communications and
networking for swarm robotics, robotic motion control and swarm
modelling, with INFOCOM 2027, Honolulu, 24 to 27 May 2027.
Six pages IEEE two-column including references. Best-selected
papers invited to extended special issue version, which could
precede journal submission if extension is substantial and venue
rules allow.

Deadline: **29 December 2026**, notification 2 February 2027,
camera ready 16 February 2027, per CFP circulated 4 December 2026
and official workshop site. That is tomorrow at check date.
Fees: no submission fee stated in CFP retrieved, conference
registration fee for INFOCOM 2027 not found in official source
retrieved, assume at least one author registration plus travel to
Honolulu if accepted and presentation required, amount unverified,
do not budget from secondary sources.

Recommendation on workshop: only if Mohammed explicitly wants a
priority timestamp and can confirm authorship, declarations and
6-page cut immediately. Current draft is journal-length, abstract
320 words, authorship placeholder, propulsion unanchored. Rushing
risks a weak archival version that complicates later journal
submission. Default recommendation is skip NetRobiCS 2027, submit
journal version properly, consider NetRobiCS 2028 or similar
workshop for extended or follow-on work.

Sources: https://netrobics2027.nws.cs.unibo.it/ and CFP text at
https://www.eclipse.org/lists/iot-pmc/msg09070.html , both
retrieved 28 December 2026. Official site retrieved text did not
include dates, dates are from CFP circulation, recheck official
site live before acting.

## Recommendation

1. **Ad Hoc Networks, subscription route, first.** Best scope fit,
   no publication fee, rolling deadline, simulation norms match.
2. IEEE IoT Journal only if Mohammed prefers IEEE venue and
   approves mandatory overlength charges and 8-page compression,
   ideally after propulsion anchor and cross-simulator subset.
3. NetRobiCS 2027 only on explicit urgent instruction from
   Mohammed, deadline 29 December 2026, otherwise skip.

Sequence: settle authorship and declarations, anchor propulsion,
cut abstract to at most 250 words and keywords to at most 7,
settle licence, push artifact branch or deposit data, then submit
Ad Hoc Networks. No GitHub push or submission without Mohammed
review and confirmation of exact final files.
