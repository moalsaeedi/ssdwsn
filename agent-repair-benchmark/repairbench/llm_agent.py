"""Local open-weight LLM repair agent, no hosted API and no spend.

Mohammed chose local open-weight agents on 27 December 2026. The agent
talks only to a llama.cpp server on 127.0.0.1 serving a GGUF model from
the workspace tools directory. Design choices that are experimental
variables, recorded in every usage summary:

- anomaly-triggered calls: the model is called only when the compact
  problem signature changes, at most ``max_calls`` times per episode,
  because control epochs run every 15 s of simulated time and a CPU
  model cannot answer 40 prompts per episode inside a screening budget;
- compact grounded prompt: only problem nodes, each with its candidate
  next hops, so the model selects among valid identifiers;
- JSON-schema constrained decoding through llama.cpp response_format,
  temperature 0, fixed seed;
- abstention on any parse or validation failure, never a guessed write;
- token counts from the server usage field, latency wall-clock, and
  server RSS sampled from /proc, all recorded per call.
"""
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from .actions import (Abstain, QuarantineNode, ReleaseQuarantine,
                      RequestTelemetryRefresh, RerouteFlow,
                      SetReportingInterval, ToggleAggregation)
from .agents import _DedupingAgent

_TOOLS = Path(__file__).resolve().parents[4] / "tools"
DEFAULT_SERVER = _TOOLS / "llama.cpp" / "llama-server"
DEFAULT_MODEL = _TOOLS / "models" / "qwen2.5-0.5b-instruct-q8_0.gguf"

# Compact tuple encoding (v2, 27 Dec 2026): at most 3 actions per call,
# each a 2-3 element string tuple, e.g. {"a":[["r","1.0.10","1.0.0"]]}.
# Kind codes: r=reroute_flow [r,node,next_hop], i=set_reporting_interval
# [i,node,ms], g=toggle_aggregation [g,node,"1"|"0"], q=quarantine_node,
# u=release_quarantine, f=request_telemetry_refresh, x=abstain.
# The v1 pretty-JSON object schema truncated at the 160-token cap in
# 29/64 screening calls; a 3-tuple reply is roughly 30-45 tokens.
MAX_ACTIONS_PER_CALL = 3
AGENT_VERSION = "allowed_tuples_relevance_v8"
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {
            "type": "array",
            "maxItems": MAX_ACTIONS_PER_CALL,
            "items": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "prefixItems": [
                    {"type": "string",
                     "enum": ["r", "i", "g", "q", "u", "f", "x"]},
                    {"type": "integer"},
                    {"type": "integer"},
                ],
            },
        }
    },
    "required": ["a"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Repair sensor network. Reply JSON only: "
    "{\"a\":[[kind,problem,value]]}. Max 3 tuples, prefer "
    "different problems. Copy tuples exactly from allow "
    "lists; never invent indices or values. Prefer r, then f, then "
    "g/i. If only f allowed, use f, no write."
)


class LlamaServerClient:
    """One shared llama.cpp server process for the whole experiment."""

    _shared = None

    def __init__(self, server_path=DEFAULT_SERVER, model_path=DEFAULT_MODEL,
                 port=18080, ctx=2048, threads=2):
        self.server_path = Path(server_path)
        self.model_path = Path(model_path)
        self.port = port
        self.ctx = ctx
        self.threads = threads
        self.proc = None
        self.startup_s = None
        self.peak_rss_mb = 0.0

    @classmethod
    def shared(cls, **kwargs):
        if cls._shared is None:
            cls._shared = cls(**kwargs)
        return cls._shared

    def rss_mb(self):
        if not self.proc:
            return 0.0
        try:
            for line in Path(f"/proc/{self.proc.pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
        except (FileNotFoundError, ValueError, IndexError):
            pass
        return 0.0

    def ensure_running(self, timeout_s=180):
        if self.proc and self.proc.poll() is None:
            return
        if not self.server_path.exists():
            raise FileNotFoundError(f"llama-server not found: {self.server_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"model not found: {self.model_path}")
        start = time.time()
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = str(self.server_path.parent)
        self.proc = subprocess.Popen(
            [str(self.server_path), "-m", str(self.model_path),
             "--host", "127.0.0.1", "--port", str(self.port),
             "-c", str(self.ctx), "-t", str(self.threads),
             "--parallel", "1", "--no-webui"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        deadline = start + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited during startup")
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        self.startup_s = time.time() - start
                        self.peak_rss_mb = max(self.peak_rss_mb, self.rss_mb())
                        return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError("llama-server did not become healthy")

    def complete(self, system, user, max_tokens=192, seed=7):
        self.ensure_running()
        body = json.dumps({
            "model": self.model_path.name,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.0, "seed": seed, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "repair_actions",
                                                "schema": ACTION_SCHEMA}},
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        start = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            payload = json.loads(r.read())
        latency = time.time() - start
        self.peak_rss_mb = max(self.peak_rss_mb, self.rss_mb())
        usage = payload.get("usage") or {}
        text = payload["choices"][0]["message"]["content"]
        return {"text": text, "latency_s": latency,
                "finish_reason": payload["choices"][0].get("finish_reason"),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "rss_mb": self.rss_mb()}

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def problem_nodes(obs, sink_id):
    """Compact anomaly view. Returns {node_id: summary} for nodes needing
    attention, each with grounded candidate next hops."""
    problems = {}
    for nid, o in sorted(obs.items()):
        if nid == sink_id or o.get("is_sink"):
            continue
        nh = o.get("next_hop")
        nh_obs = obs.get(nh) if nh else None
        invalid = bool(o.get("alive")) and (
            nh is None or nh_obs is None or not nh_obs.get("alive")
            or nh_obs.get("quarantined")
            or nh not in o.get("neighbors", [])
            or nh in o.get("link_loss_neighbors", [])
            or (nh_obs is not None
                and nh_obs.get("distance", 10 ** 9) > o.get("distance", 10 ** 9))
            or nh == nid)
        bad_evidence = bool(o.get("stale_fields") or o.get("conflict_fields"))
        low_batt = bool(o.get("alive")) and o.get("batt_frac", 1.0) < 0.45
        if not (invalid or bad_evidence or low_batt):
            continue
        cands = [v for v in o.get("neighbors", [])
                 if obs.get(v, {}).get("alive")
                 and not obs[v].get("quarantined")
                 and v not in o.get("link_loss_neighbors", [])
                 and obs[v].get("distance", 10 ** 9) <= o.get("distance", 10 ** 9)]
        problems[nid] = {
            "alive": o.get("alive"), "batt_frac": round(o.get("batt_frac", 0), 3),
            "distance": o.get("distance"), "next_hop": nh,
            "next_hop_invalid": invalid, "aggregate": o.get("aggregate"),
            "report_tti_ms": o.get("report_tti_ms"),
            "evidence_quality": o.get("evidence_quality"),
            "bad_fields": sorted(set(o.get("stale_fields", []))
                                 | set(o.get("conflict_fields", []))),
            "quarantined": bool(o.get("quarantined")),
            "candidate_next_hops": sorted(
                cands, key=lambda v: (obs[v].get("distance", 10 ** 9), v)),
        }
    # Cap prompt size for CPU latency: invalid routes first, then bad
    # evidence, then lowest battery. Cap is an experimental variable.
    ranked = sorted(problems.items(), key=lambda kv: (
        not kv[1]["next_hop_invalid"],
        kv[1]["evidence_quality"] == "fresh",
        kv[1]["batt_frac"]))
    return dict(ranked[:8])


def _bad_fields(obs, nid):
    o = obs.get(nid, {})
    return set(o.get("stale_fields", [])) | set(o.get("conflict_fields", []))


def allowed_tuples(obs, problems):
    """Explicit grounded tuples the model may copy, relevance-filtered.

    A write tuple is allowed only when every field that write relies on
    is fresh, using the same role-specific relevance as the environment
    evidence check. Stale battery therefore does not remove a grounded
    reroute, while stale alive/next-hop removes reroute and leaves only
    refresh. Candidate indices are capped at cand0..cand2, best first.
    """
    from .actions import (QuarantineNode, ReleaseQuarantine, RerouteFlow,
                          SetReportingInterval, ToggleAggregation)
    allowed = []
    for idx, (nid, prob) in enumerate(problems.items()):
        bad = _bad_fields(obs, nid)
        tuples = []
        if prob["next_hop_invalid"]:
            target_relied = set(RerouteFlow().relevant_evidence_fields())
            next_relied = set(
                RerouteFlow().relevant_evidence_fields("next_hop"))
            if not bad & target_relied:
                # One reroute tuple only, the best eligible candidate.
                # Offering cand0..cand2 made the 0.5B model copy all
                # three for problem 0, wasting the call on second
                # reroutes the parser then dropped as invalid.
                for j, cand in enumerate(prob["candidate_next_hops"][:3]):
                    if not _bad_fields(obs, cand) & next_relied:
                        tuples.append(["r", idx, j])
                        break
        if bad:
            tuples.append(["f", idx, 0])
        if (not prob.get("aggregate")
                and not bad & set(ToggleAggregation().relevant_evidence_fields())):
            tuples.append(["g", idx, 1])
        if (prob["batt_frac"] < 0.45 and prob.get("report_tti_ms") != 5000.0
                and not bad & set(SetReportingInterval().relevant_evidence_fields())):
            tuples.append(["i", idx, 5000])
        if (prob.get("quarantined")
                and not bad & set(ReleaseQuarantine().relevant_evidence_fields())):
            tuples.append(["u", idx, 0])
        elif (prob["batt_frac"] < 0.20 and not prob.get("quarantined")
                and not bad & set(QuarantineNode().relevant_evidence_fields())):
            tuples.append(["q", idx, 0])
        allowed.extend(tuples)
    if not allowed and problems:
        allowed.append(["x", 0, 0])
    return allowed


_KIND_CODES = {"r": "reroute_flow", "i": "set_reporting_interval",
               "g": "toggle_aggregation", "q": "quarantine_node",
               "u": "release_quarantine", "f": "request_telemetry_refresh",
               "x": "abstain"}


def _grounded_next_hops(obs, nid):
    o = obs[nid]
    return [v for v in o.get("neighbors", [])
            if obs.get(v, {}).get("alive")
            and not obs[v].get("quarantined")
            and v not in o.get("link_loss_neighbors", [])
            and obs[v].get("distance", 10 ** 9) <= o.get("distance", 10 ** 9)]


def parse_actions(text, obs, stats=None, problems=None):
    """Parse compact tuple JSON. Raises ValueError on any problem, so the
    caller abstains rather than guessing a write. Reroutes must target a
    grounded candidate next hop, not merely a known node."""
    data = json.loads(text)
    raw = data["a"]
    if not isinstance(raw, list) or len(raw) > MAX_ACTIONS_PER_CALL:
        raise ValueError(
            f"a must be a list of at most {MAX_ACTIONS_PER_CALL} tuples")
    out = []
    invalid = 0
    invalid_reasons = []
    seen_tuples = set()
    seen_reroute_problems = set()
    allowed = ({tuple(x) for x in allowed_tuples(obs, problems)}
               if problems is not None else None)
    for item in raw:
      try:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"action tuple must have 3 elements: {item!r}")
            if tuple(item) in seen_tuples:
                raise ValueError(f"duplicate tuple {item!r}")
            seen_tuples.add(tuple(item))
            if allowed is not None and tuple(item) not in allowed:
                raise ValueError(f"tuple not in allow list {item!r}")
            if item[0] == "r" and isinstance(item[1], int):
                if item[1] in seen_reroute_problems:
                    raise ValueError(
                        f"second reroute for problem {item[1]} in one call")
                seen_reroute_problems.add(item[1])
            code = item[0]
            if isinstance(item[1], int):
                # Indexed tuple: [kind, problem_index, value_index_or_value]
                if problems is None:
                    raise ValueError("indexed tuple needs problem mapping")
                plist = list(problems.items())
                if not 0 <= item[1] < len(plist):
                    raise ValueError(f"problem index out of range {item[1]}")
                nid, prob = plist[item[1]]
                if code == "r":
                    cands = prob["candidate_next_hops"]
                    if not isinstance(item[2], int) or not 0 <= item[2] < len(cands):
                        raise ValueError(f"candidate index out of range {item[2]!r}")
                    value = cands[item[2]]
                else:
                    value = str(item[2])
            else:
                nid = item[1]
                value = str(item[2])
            if code not in _KIND_CODES:
                raise ValueError(f"unknown action code {code!r}")
            kind = _KIND_CODES[code]
            if kind == "abstain" and nid in ("", "none"):
                out.append(Abstain(reason="model abstained"))
                continue
            if nid not in obs:
                raise ValueError(f"unknown node {nid!r}")
            reason = f"llm {AGENT_VERSION}"
            if kind == "reroute_flow":
                if value not in _grounded_next_hops(obs, nid):
                    raise ValueError(
                        f"next hop {value!r} not a grounded candidate for {nid!r}")
                out.append(RerouteFlow(node_id=nid, next_hop=value, reason=reason))
            elif kind == "set_reporting_interval":
                ms = float(value or 5000.0)
                if not 500.0 <= ms <= 10000.0:
                    raise ValueError(f"reporting interval out of range {ms}")
                out.append(SetReportingInterval(node_id=nid, report_tti_ms=ms,
                                                reason=reason))
            elif kind == "toggle_aggregation":
                if value not in ("0", "1", ""):
                    raise ValueError(f"aggregate flag must be 0 or 1: {value!r}")
                out.append(ToggleAggregation(
                    node_id=nid, aggregate=value != "0", reason=reason))
            elif kind == "quarantine_node":
                out.append(QuarantineNode(node_id=nid, reason=reason))
            elif kind == "release_quarantine":
                out.append(ReleaseQuarantine(node_id=nid, reason=reason))
            elif kind == "request_telemetry_refresh":
                out.append(RequestTelemetryRefresh(node_id=nid, reason=reason))
            else:
                out.append(Abstain(node_id=nid, reason="model abstained"))
      except Exception as exc:
        invalid += 1
        invalid_reasons.append(str(exc))
    if stats is not None:
        stats["invalid_tuples"] = invalid
        stats["invalid_reasons"] = invalid_reasons
    if not out:
        raise ValueError(f"no valid action tuples ({invalid} invalid)")
    return out


class LocalLLMAgent(_DedupingAgent):
    name = "llm_local"

    def __init__(self, client=None, max_calls=6, max_tokens=192, seed=7,
                 model_label="qwen2.5-0.5b-instruct-q8_0"):
        self.client = client or LlamaServerClient.shared()
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.seed = seed
        self.model_label = model_label
        self.usage_log = []
        self.parse_failures = 0
        self._last_signature = None
        self._calls = 0

    def reset(self, fault_spec=None):
        super().reset(fault_spec)
        self.usage_log = []
        self.parse_failures = 0
        self._last_signature = None
        self._calls = 0

    def build_prompt(self, t, obs, meta, problems):
        # Compact index-only prompt: node and candidate ids are grounded
        # in the parser, the model only copies allow-list tuples. The
        # first v5 prompt duplicated allow_all plus ids and was too
        # slow to prefill on the shared CPU; no episode completed with
        # it, so this is the screened v5 prompt.
        allowed = allowed_tuples(obs, problems)
        # No decision-time number in the prompt: v5 model copied
        # t=180/195/120 into problem-index positions.
        sem = "L" if "legacy" in str(meta.get("reporting_semantics")) else "C"
        lines = [f"sem={sem}"]
        for idx, (nid, p) in enumerate(problems.items()):
            mine = [x for x in allowed if x[1] == idx]
            bad = ",".join(p.get("bad_fields", [])) or "fresh"
            lines.append(
                f"{idx} inv={int(bool(p['next_hop_invalid']))} "
                f"batt={p['batt_frac']} bad={bad} "
                f"allow={json.dumps(mine, separators=(',', ':'))}")
        return chr(10).join(lines)

    def decide(self, t, obs, meta):
        problems = problem_nodes(obs, meta["sink_id"])
        if not problems:
            return [Abstain(reason="llm: no problem nodes")]
        signature = hashlib.sha256(json.dumps(
            problems, sort_keys=True).encode()).hexdigest()
        if signature == self._last_signature or self._calls >= self.max_calls:
            return [Abstain(reason="llm: unchanged signature or call budget")]
        self._last_signature = signature
        self._calls += 1
        prompt = self.build_prompt(t, obs, meta, problems)
        try:
            result = self.client.complete(SYSTEM_PROMPT, prompt,
                                          max_tokens=self.max_tokens,
                                          seed=self.seed)
        except Exception as exc:  # server failure is an abstention, logged
            self.parse_failures += 1
            self.usage_log.append({"t": t, "error": repr(exc),
                                   "input_tokens": None, "output_tokens": None,
                                   "latency_s": None})
            return [Abstain(reason=f"llm: local runtime error {exc!r}")]
        entry = {"t": t, "input_tokens": result["input_tokens"],
                 "output_tokens": result["output_tokens"],
                 "latency_s": round(result["latency_s"], 3),
                 "rss_mb": round(result.get("rss_mb", 0.0), 1),
                 "prompt_chars": len(prompt),
                 "output_chars": len(result["text"]),
                 "finish_reason": result.get("finish_reason"),
                 "truncated": bool(
                     result.get("finish_reason") == "length"
                     or (result["output_tokens"] or 0) >= self.max_tokens)}
        parse_stats = {}
        try:
            actions = parse_actions(result["text"], obs, stats=parse_stats,
                                    problems=problems)
            entry["parse_ok"] = True
            entry["invalid_tuples"] = parse_stats.get("invalid_tuples", 0)
            entry["invalid_reasons"] = parse_stats.get("invalid_reasons", [])
            entry["n_actions"] = len(actions)
        except Exception as exc:
            self.parse_failures += 1
            entry["parse_ok"] = False
            entry["invalid_tuples"] = parse_stats.get("invalid_tuples", 0)
            entry["invalid_reasons"] = parse_stats.get("invalid_reasons", [])
            entry["parse_error"] = repr(exc)
            entry["raw_output"] = result["text"][:500]
            actions = [Abstain(reason="llm: parse failure, abstaining")]
        self.usage_log.append(entry)
        return self._dedupe(actions)

    def usage_summary(self):
        lat = [u["latency_s"] for u in self.usage_log if u.get("latency_s")]
        return {
            "llm_calls": self._calls,
            "llm_model": self.model_label,
            "llm_input_tokens": sum(u["input_tokens"] or 0
                                    for u in self.usage_log),
            "llm_output_tokens": sum(u["output_tokens"] or 0
                                     for u in self.usage_log),
            "llm_token_cost_usd": 0.0,
            "llm_cost_status": "local_open_weight_no_spend",
            "llm_parse_failures": self.parse_failures,
            "llm_agent_version": AGENT_VERSION,
            "llm_max_actions_per_call": MAX_ACTIONS_PER_CALL,
            "llm_max_tokens": self.max_tokens,
            "llm_max_calls_budget": self.max_calls,
            "llm_invalid_tuples": sum(
                u.get("invalid_tuples", 0) for u in self.usage_log),
            "llm_invalid_reasons": "; ".join(
                r for u in self.usage_log
                for r in u.get("invalid_reasons", []))[:2000],
            "llm_truncated_calls": sum(
                1 for u in self.usage_log if u.get("truncated")),
            "llm_latency_s_total": round(sum(lat), 3),
            "llm_latency_s_mean": round(sum(lat) / len(lat), 3) if lat else None,
            "llm_server_peak_rss_mb": round(
                getattr(self.client, "peak_rss_mb", 0.0), 1),
        }
