# S1 defect fixes

| Defect (audit) | Enhanced fix in core.py | Legacy |
|---|---|---|
| Fixed 5 s reporting, phase-only | `report_times`: period == commanded interval | 5 s cycle, phase shift |
| Broken flow expiry + permanent REPORT drop | `FlowTable.expire` deletes entries (`del self.entries[n]`); drop rule expires, reporting resumes (tested) | never expires |
| Neighbour >26 reports zero | `neighbour_pages` chunks at 26 with page/pages/total; `reassemble_neighbours` validates completeness | zero neighbours |
| Flat energy | `Energy.tx/rx` = current × airtime (bytes×8/250 kbps); distinct idle/sleep/keep-alive states, per-state accounting; `dead()` for stop-forwarding | flat 19.7 mC RX, TX on sendto duration |
| Uncosted ZeroMQ side channel | `SideChannel` off by default; if enabled, charged airtime delay + TX energy | on, free |
| Delay censoring 200 ms | `DelayMetrics` records all samples; per-flow stats, no shared buffer | drops >200 ms, counted |
| Flow match windows unevaluated | `Window` eq/ne/lt/le/gt/ge/in/range on any field; explicit priority then specificity; packet-in reachable when no match | src/dst/type eq only, wildcard |
| PPO ratio/action defects | `ppo_ratio` same stored action under new/old policy; clipped objective; `prepare_actions` identity+clip (executed == stored); bearing over full [0,2pi), best not last | cross-node MinMax renormalisation |
| Routing weight inversion | `link_cost = 1-quality`, Dijkstra minimises cost, refreshable via `set_link`, src..dst order | cost = quality (prefers worse) |
| Aggregation delta expiry | `Aggregator` TTL expiry forces full report, cache expiry, timer `flush_due` | no timer flush |
| Seed unused / wall-clock reseeding | `SeedManager` SHA-256-derived per-stream RNGs from master seed; reproducible, stream-independent | n/a (not reproduced; determinism kept) |
| No tests | 29 deterministic unittest tests, no sockets/wall clock | legacy behaviours also tested |

## Legacy compatibility
Legacy mode reproduces the audited *semantics* above so old vs new can be
compared on identical inputs. It is not wire/API compatible with the
original process-per-node harness, and legacy numbers must not support
headline claims (per audit §12).

## Remaining gaps (honest)
1. **Original tree not copied/patched** — blocked by the execution-risk
   notice described in README; needs explicit user approval naming the
   copy/patch/run step. This core must then be ported into that tree
   (node workers, controller graph, agents) and re-tested there.
2. No packet wire codec here (header/entry/stat truncation, payload slice,
   OPEN_PATH off-by-one from audit S2 are not reimplemented).
3. No MAC/contention, propagation, 6LoWPAN fragmentation, or
   process-per-node emulation; energy currents are explicit parameters,
   not calibrated to hardware.
4. PPO is the correct ratio/objective core only; no neural policy,
   forecasting target, actuation-rights equalisation in a live agent loop,
   or evaluation protocol.
5. Aggregation is state-delta logic only, not the original byte encoding.
6. Integration staging in `validation/integration/` was not modified or
   executed in this task.
