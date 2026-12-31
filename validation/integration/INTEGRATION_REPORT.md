# Integration report: typed Track F/I interfaces on original SSDWSN (staging)

Date: 2026-12-29. Scope: adapter in `validation/integration/`, against a
staging copy of the original code. The original clone
(`~/workspace/research/mp-atcnsf/ssdwsn`) was not modified (sha256 of all
31 `ssdwsn/**/*.py` files verified unchanged after the work; only
pre-existing untracked `__pycache__/` in that clone).

## What was built

- `staging/ssdwsn/`: byte-identical copy of the original `ssdwsn/*.py`
  package (31 files, `diff -r` clean apart from excluded `util/plot` web
  assets and `util/resources/sample.wav`), plus `LICENSE`, `CITATION.cff`
  and `staging/MANIFEST.sha256`.
- `adapter/core.py` (~600 lines, typed, stdlib only): `NodeRegistry`,
  `TopologyAdapter`, `EnergyAdapter`, `ReportingAdapter`,
  `RoutingAdapter`, `ControllerActionAdapter`, DRL_ACTION encode/decode,
  mismatch registry `MISMATCHES` (M1-M12). Importing the adapter inserts
  `staging/` first on `sys.path` and refuses an `ssdwsn` module already
  imported from another location, so the original clone cannot be used
  by accident.
- `tests/test_adapter_equivalence.py`: 33 deterministic tests importing
  the real Track F `repairbench.actions/topologies`, fastsim
  `Topology/SimConfig`, Track I `swarm.World`, and the staging original
  classes. No sockets, no wall clock (timestamps are parameters), fixed
  seeds. Result: **33 passed** (`python3 -m unittest discover -s tests`,
  run twice with identical results).

## Mapping: topology / reporting / routing / energy / controller actions

| Typed side | Original side | Status |
|---|---|---|
| fastsim `Topology/NodeSpec` (`1.0.i`, pos, batt, datatype) | `Addr` (2-byte), `Neighbor` tables, `Graph.setupNode` attribute dict (replica), archived `outputs/topo/*.json` shape | exact for i<=255; re-encoded hi/lo above (M1) |
| Track I `World` (static indices, robot indices, sink coordinate) | same, with invented id scheme sink `1.0.0`, statics `1.0.1..`, robots after statics; range 42 m | partial (M8) |
| Unit-disk adjacency, BFS sink distance | `Node.initNeighborTable` range rule, beacon `sinkDistance` fixed point | exact, tested equal to fastsim on grid/random topologies |
| `NodeState.batt` float mC, `batt_frac` | `Dischargable/Chargable` battery objects | exact legacy charges; int truncation, falsy-zero and sink quirks guarded/documented (M2, M5) |
| Energy: tx/rx/keep-alive, Track F write cost 19.7 mC | `Battery.transmitRadio/receivedRadio/keepAlive` | exact legacy (rx flat 19.7/packet); corrected rx differs (M5) |
| `SetReportingInterval`, fastsim `report_tti_ms`, semantics label | `Node.rptti` + `reportWorker` period; DRL_RT field of `ConfigProperty.DRL_ACTION` | partial: legacy phase-only 5 s, wrap >5000 ms, controller-name gate (M6) |
| Track I global `report_tti` (`act_reporting`) | per-node `rptti`, fanned out to all motes | partial (M6) |
| `RerouteFlow(node, next_hop)` | `Entry{Window P.SRC==node, ForwardUnicastAction}`, sent as `ConfigPacket(ADD_RULE)`; also DRL_NH field | exact at wire level, round-trip tested; matches all packet types from the node |
| fastsim default next hop (min sink distance) | `app/routing.Dijkstra` over `Graph.addEdge` quality weights (replica) | diverges in general (M7); both implemented and compared |
| `ToggleAggregation`, Track I `act_aggregation` | `ConfigPacket(IS_AGGR)` -> `Node.isAggr` report merging; DRL_AG field | partial: mechanism differs (M6) |
| `QuarantineNode` / `ReleaseQuarantine`, `act_quarantine` | nearest: `DropAction` entry DST=sink,SRC=node,TYP=REPORT (DRL_DR), removed via `REM_RULE` | partial: data/forwarding/beacons still flow (M9) |
| `RequestTelemetryRefresh`, `act_refresh` | nearest: `ConfigPacket` read `DIST` | no equivalent (M9) |
| `Rollback`, Track I snapshot rollback | none (`RESET` reinitialises, does not restore) | no equivalent (M9) |
| `Abstain` | send nothing | exact (no-op), but no accounting |
| Track I `act_move` (motion/propulsion/collision) | none; `Graph.updatePosition` only edits controller view | no equivalent (M8) |
| Track I `act_reroute` (clear corrupt rule) | `RerouteFlow` to current fastsim next hop | partial: original has no corrupt-rule state |
| Guardrails / evidence check / budgets (Track F env, Track I `act_*`) | none in original controller/node | no equivalent (M9) |

Original classes actually instantiated: `Addr`, `Battery`,
`Dischargable`, `Chargable`, `Neighbor`, `Constants`, `Window`, `Entry`,
`Stat`, `ForwardUnicastAction`, `DropAction`, `ConfigPacket`,
`ConfigProperty`. These are the stdlib-only subset and are the wire/state
primitives typed actions become.

Not instantiated: `Node/Mote/Sink`, `Controller` (and subclasses),
`Graph`, `Dijkstra`. They import zmq/aiofiles/netifaces/janus/networkx/
pandas/torch (absent here: `networkx` import fails), bind sockets, need
mac802154_hwsim interfaces and run wall-clock asyncio workers. Their
relevant pure logic is replicated faithfully and labelled as replica:
`reportWorker` period, `execWriteConfig` DRL_ACTION parsing incl. the
ATCP/MP-ATCNSF controller-name gate, `Graph.addEdge` weight,
`Graph.setupNode` battery-based sink test, `Dijkstra` minimisation.

## Equivalence evidence (tests)

- Staging isolation: `ssdwsn.__file__` resolves under `staging/`, not the
  original clone.
- Topology: adapter adjacency/distances equal fastsim `sink_distances`
  exactly on a seeded grid topology; deterministic repeat on random
  topology; neighbour table ports/RSSI bounds/`tosinkdist` checked.
- Energy: tx 17.4*t, rx flat 19.7 (t=0.001 and t=10), keep-alive 8*t,
  clamp at 0, sink never discharges, Track F write cost = one legacy rx;
  `SimConfig` defaults equal `Constants` (battery, RP_TTI, radio rates,
  antRange 100 m).
- Reporting: legacy period 5000 ms for rptti in {100,1500,3000,5000};
  60000 ms request wraps to 55000; non-ATCP/MP controller cannot set it.
- Routing/actions: reroute `Entry` byte round-trip (`FORWARD_U 0.1`,
  permanent stats, WC key `src:3.*`); DRL_ACTION encode/decode incl.
  gate; quarantine entry is `DROP`; refresh/rollback report
  `no_equivalent`; Track I world (20 static + 3 robots, seed 7) maps to
  24 registry nodes, `act_move`/`act_refresh` no equivalent, global
  reporting fans out to 23 motes.

## Mismatches and gaps (M1-M12, also in `adapter/core.py`)

- **M1 ids (semantic):** typed `1.0.i`, i>255 (500/1000-mote tiers) does
  not fit 2-byte `Addr`; adapter re-encodes index hi/lo (`1.0.500` ->
  wire `1.1.244`), so wire id differs from typed id. `Addr("1.0.7")`
  itself silently becomes `0.1`.
- **M2 energy (semantic):** int-truncated level reads;
  `Dischargable(0)` becomes `MAX_LEVEL` (falsy check, guarded in
  adapter); `Chargable` sink ignores initial level, never discharges,
  unlike Track I robots (8,000,000 mC, propulsion drain).
- **M3 topology (semantic):** `Graph.setupNode` decides `issink` by
  `batt == MAX_LEVEL` (9,000,000), not role; any other sink battery is
  misclassified, tested.
- **M4 topology (semantic):** no RSSI/link quality in fastsim/Track I;
  original `Neighbor`/graph edges carry propagation-model RSSI. Adapter
  surrogate is distance-linear in [180,255], so edge weights differ from
  a live original run.
- **M5 energy (semantic):** legacy rx flat 19.7 mC/packet vs corrected
  19.7*t (equal only at t=1 s); original tx charge is timed around
  `sendto`, not airtime, so live energy will differ from both.
- **M6 reporting/aggregation (semantic):** legacy rptti phase-only;
  DRL_RT wraps >5000 ms once and is controller-name gated; Track F range
  100..60000 ms per node vs original effective [0,5000] phase; Track I
  single global tti with 3.33x epoch factor vs per-node. Aggregation
  mechanisms differ (report-cache merging vs v2 suppression/batching vs
  Track I epoch suppression fraction).
- **M7 routing (semantic):** original `Dijkstra` minimises a
  higher-is-better quality weight, fastsim minimises sink distance;
  routes can diverge. `Dijkstra.getRoute` also caches `p.reverse()`
  (None), so live callers may not receive the computed path at all.
- **M8 Track I (blocker):** no robots/motion/propulsion/collision/
  coverage tasks/drift/stuck state in original; radio 42 m vs 100 m;
  geometry and id scheme are adapter inventions.
- **M9 controller actions (blocker):** no guardrails, evidence check,
  change/energy budgets, abstention accounting, telemetry refresh,
  true quarantine, snapshot/rollback, or delivery acknowledgement.
  Config delivery is fire-and-forget via the sink proxy with an explicit
  path; adapter builds packets but cannot confirm node-side execution.
- **M10 runtime (blocker):** live `Node/Controller/Graph` execution is
  not deterministically runnable here (missing deps, sockets,
  mac802154_hwsim, wall clock). Equivalence is therefore at
  wire/state-primitive and replicated-pure-logic level, not episode
  level. Closing this needs a dependency-complete environment plus a
  virtual-clock harness, or porting those classes.
- **M11 faults (semantic):** typed fault injection (link loss,
  partition, faulty telemetry, hotspot, rule corruption, stuck, drift)
  has no original API.
- **M12 telemetry (semantic):** fastsim/Track F telemetry fields vs
  `Graph.getState` vector overlap only partly; delay/throughput/counter
  rates have no typed counterpart, stale/conflict fields none original.

## Recommended next steps (not done, need direction)

1. Decide whether wire-id re-encoding (M1) is acceptable for 500/1000
   tiers or whether typed ids should change to hi/lo form upstream.
2. If episode-level equivalence is required, provision the original
   dependency stack in staging and add a virtual-clock, socket-free
   harness around `Node/Controller/Graph`; expect M5/M7 divergences to
   surface as metric differences, not adapter bugs.
3. Any merge of this adapter into the real repository/branch is a
   separate, explicitly approved step; this staging tree is review-only.
