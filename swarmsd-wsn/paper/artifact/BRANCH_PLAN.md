# Track I branch plan, not executed

No GitHub push has been made. Mohammed decision 28 December 2026:
wait until confirmatory results, then push branches. Confirmatory
results are now in, 12800 of 12880 episodes, but push still needs
his approval of branch scope and licence settlement. Never push to
main without his review.

## Proposed branch

Repository: moalsaeedi/ssdwsn, existing connected repository,
read access verified earlier in program. Confirm write route and
branch protection live before pushing.

Branch name proposal: `track-i-swarmsd`
Alternative if per-paper branches preferred:
`paper/swarmsd-wsn-confirmatory`

Base: current main HEAD at push time, recorded in commit message.
Do not rebase or force-push. One branch, reviewable pull request
draft if Mohammed wants, merge only on his instruction.

## Proposed contents

```text
swarmsd-wsn/
  README.md            artifact README, claim limits intact
  LICENSE              only after licence decision, see placeholder
  CITATION.cff         only after licence and authorship confirmed
  protocol/CONFIRMATORY_PROTOCOL.md
  manuscript/main.tex  only if Mohammed wants manuscript in repo,
                       otherwise keep manuscript in Overleaf or local
  src/swarm/           sim.py, actor_critic.py, __init__.py
  runners/             run_screening.py, run_harder.py,
                       run_confirmatory.py, cross_replay.py
  tests/test_swarm.py  18 tests
  results/
    RESULTS.md
    confirmatory_summary.csv
    confirmatory_meta.json
    confirmatory_cross_replay.json
    confirmatory_learned.json
    harder_summary.csv, harder_meta.json
    screening_summary.csv, screening_meta.json
    raw/               tier JSON and CSV, about 27 MB total pack,
                       consider Git LFS or release asset or data
                       repository deposit instead of git history
  artifact/
    INVENTORY.md, INVENTORY.sha256
    VENUE_RECOMMENDATION.md, BLOCKERS.md
```

Decision needed: raw results in git, Git LFS, GitHub release asset,
or external data repository such as Zenodo with DOI. Ad Hoc
Networks research data Option C requires deposit and link, so a
DOI-bearing deposit may serve both artifact and journal. Do not
commit __pycache__, logs with local paths, or model files.
Check every file for credentials, personal data and absolute paths
before push. Inventory hashes must be recomputed after any
restructure, paths in INVENTORY.sha256 are relative to
ssdwsn-program and will change in branch layout.

## Commit sequence proposal

1. Add simulator, runners, tests, README reproduction, claim limits.
2. Add protocol and RESULTS record.
3. Add summary and metadata results, raw results or deposit link.
4. Add licence and citation only after Mohammed confirms licence
   and authorship.
5. Tag proposal after review: `swarmsd-wsn-confirmatory-v1`.

Each commit message states confirmatory completion 12800 of 12880,
LLM subset not run, no hardware claim. No commit claims PPO,
cross-simulator validation, or anchored propulsion unless those
blockers are actually resolved.

## Pre-push checklist

- Mohammed approves branch name, contents, manuscript inclusion,
  raw-data route.
- Licence settled, GPL-3.0 against GPL-3.0, see
  LICENCE_PLACEHOLDER.md. LICENSE and CITATION.cff must agree.
- Authorship confirmed for CITATION.cff, no placeholder authors.
- Tests pass on clean checkout, 18 tests.
- Hashes recomputed, inventory matches branch contents.
- No secrets, no personal data beyond approved author metadata,
  no __pycache__.
- README reproduction commands tested from branch layout paths.
