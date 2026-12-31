"""A language model as the controller's decision maker.

The ``llm`` controller routes like ``link-quality`` (minimum ETX). Every
``control_interval`` seconds of simulated time it describes the network, as
the controller sees it from reports, to a language model and applies the
actions the model returns:

    view (reports only) --prompt--> model --JSON--> checked actions --CONFIG packets--> nodes

Three things keep the results honest:

* **Decision latency.** Simulated time does not move while the model answers,
  so the actions take effect ``decision_delay`` seconds after the decision
  (a fixed value, or ``"measured"``: the model's real response time).
* **Reproducibility.** Every response is cached under a hash of the prompt
  and the model settings. Re-running a seed replays the same responses, and
  ``offline: true`` refuses to call the model at all.
* **Guardrails.** Only the actions in :attr:`LLMController.ACTIONS` exist.
  An action that names an unknown node or a sink, or a value out of range, is
  rejected and counted; it never reaches the network. Applied actions travel
  in-band as CONFIG packets and can be lost like any other.

Backends: ``openai`` (any server with the OpenAI chat-completions API:
llama.cpp's ``llama-server``, Ollama, vLLM, LM Studio or a hosted service),
``anthropic`` (the Messages API), ``none`` (never acts), any backend added
with :func:`register_llm_backend`, or, from Python, a function
``fn(system, user) -> str``. See docs/llm.md.
"""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

from ssdwsn.sim.controller import ControllerAPI, LinkQualityController, register_controller
from ssdwsn.sim.node import NO_ROUTE


class LLMError(RuntimeError):
    """The model could not be reached or returned no usable answer."""


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------
LLM_BACKENDS = {}


def register_llm_backend(name):
    """Class decorator: make an :class:`LLMBackend` available as ``backend: name``."""
    def deco(cls):
        if not (isinstance(cls, type) and issubclass(cls, LLMBackend)):
            raise TypeError("register_llm_backend expects an LLMBackend subclass")
        cls.name = name
        LLM_BACKENDS[name] = cls
        return cls
    return deco


class LLMBackend:
    """Sends one prompt to a model. ``complete`` returns ``(text, usage)``,
    usage being a dict with ``input_tokens`` and ``output_tokens``."""

    name = None
    #: responses of this backend may be cached (False for local functions,
    #: whose behaviour can change between runs without the cache key changing)
    cacheable = True

    def __init__(self, ctrl):
        self.c = ctrl

    def identity(self):
        """What, besides the prompt, determines the answer (part of the cache key)."""
        c = self.c
        return {"backend": self.name, "model": c.model, "temperature": c.temperature,
                "max_tokens": c.max_tokens, "seed": c.seed, "response_format": c.response_format}

    def complete(self, system, user, schema):
        raise NotImplementedError


def _post_json(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers=dict({"Content-Type": "application/json"}, **headers))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:400]
        raise LLMError("%s answered HTTP %d: %s" % (url, e.code, detail)) from None
    except (urllib.error.URLError, OSError) as e:
        raise LLMError("cannot reach %s: %s" % (url, getattr(e, "reason", e))) from None
    except ValueError:
        raise LLMError("%s did not answer with JSON" % url) from None


@register_llm_backend("openai")
class OpenAICompatibleBackend(LLMBackend):
    """Any server with the OpenAI chat-completions API.

    ``url`` is the API base (default ``http://127.0.0.1:8080/v1``, llama.cpp's
    ``llama-server``; Ollama is ``http://127.0.0.1:11434/v1``). A key is sent
    only if ``api_key_env`` names an environment variable that holds one.
    """

    default_url = "http://127.0.0.1:8080/v1"

    def complete(self, system, user, schema):
        c = self.c
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": c.max_tokens}
        if c.model:
            body["model"] = c.model
        if c.temperature is not None:
            body["temperature"] = c.temperature
        if c.seed is not None:
            body["seed"] = c.seed
        if c.response_format == "json_schema":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "sdwsn_actions", "schema": schema}}
        elif c.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        headers = {}
        if c.api_key_env:
            key = os.environ.get(c.api_key_env)
            if not key:
                raise LLMError("environment variable %s (api_key_env) is not set" % c.api_key_env)
            headers["Authorization"] = "Bearer " + key
        url = (c.url or self.default_url).rstrip("/") + "/chat/completions"
        r = _post_json(url, body, headers, c.timeout_s)
        try:
            text = r["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError("%s: no choices[0].message.content in the answer" % url) from None
        u = r.get("usage") or {}
        return text, {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}


@register_llm_backend("anthropic")
class AnthropicBackend(LLMBackend):
    """The Anthropic Messages API. Needs ``model`` and a key in
    ``ANTHROPIC_API_KEY`` (or the variable named by ``api_key_env``)."""

    default_url = "https://api.anthropic.com/v1"

    def complete(self, system, user, schema):
        c = self.c
        env = c.api_key_env or "ANTHROPIC_API_KEY"
        key = os.environ.get(env)
        if not key:
            raise LLMError("environment variable %s is not set" % env)
        if not c.model:
            raise LLMError("the anthropic backend needs a model: set controller_params.llm.model")
        body = {"model": c.model, "max_tokens": c.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}
        if c.temperature is not None:
            body["temperature"] = c.temperature
        url = (c.url or self.default_url).rstrip("/") + "/messages"
        r = _post_json(url, body, {"x-api-key": key, "anthropic-version": "2023-06-01"}, c.timeout_s)
        text = "".join(b.get("text", "") for b in r.get("content") or [] if b.get("type") == "text")
        u = r.get("usage") or {}
        return text, {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}


@register_llm_backend("none")
class NoActionBackend(LLMBackend):
    """Answers ``{"actions": []}`` without calling a model: the control loop
    with an agent that never acts (and a way to look at the prompts)."""

    cacheable = False

    def complete(self, system, user, schema):
        return '{"actions": [], "reason": "no model"}', {"input_tokens": 0, "output_tokens": 0}


class _FunctionBackend(LLMBackend):
    cacheable = False

    def __init__(self, ctrl, fn):
        super().__init__(ctrl)
        self.fn = fn
        self.name = "function:" + getattr(fn, "__qualname__", type(fn).__name__)

    def complete(self, system, user, schema):
        out = self.fn(system, user)
        if isinstance(out, tuple):
            return out[0], dict(out[1])
        return out, {"input_tokens": 0, "output_tokens": 0}


# --------------------------------------------------------------------------
# response cache
# --------------------------------------------------------------------------
class ResponseCache:
    """One JSON file per answer, named by the hash of everything that
    determines it. Safe for parallel runs (atomic writes)."""

    def __init__(self, directory):
        self.dir = os.path.expanduser(directory)

    @staticmethod
    def key(identity, system, user):
        blob = json.dumps({"id": identity, "system": system, "user": user}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _path(self, key):
        return os.path.join(self.dir, key[:2], key + ".json")

    def get(self, key):
        try:
            with open(self._path(key)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def put(self, key, entry):
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w") as f:
            json.dump(entry, f, indent=1)
        os.replace(tmp, path)


def parse_actions(text):
    """The ``actions`` list of a model answer, or None if there is none.

    Accepts plain JSON, JSON inside a code fence or surrounded by prose, and
    a bare list of actions.
    """
    text = (text or "").strip()
    candidates = [text]
    m = re.search(r"\{.*\}|\[.*\]", text, re.S)
    if m and m.group(0) != text:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("actions"), list):
            return obj["actions"]
    return None


# --------------------------------------------------------------------------
# model settings, cache and accounting (shared by the controller and the supervisor)
# --------------------------------------------------------------------------
class LLMClient:
    """Mixin: the model parameters, the response cache and ``_ask``. The class
    using it defines ``action_schema()`` and a ``stats`` dict."""

    #: "openai", "anthropic", "none", a registered backend name, or a function fn(system, user) -> str
    backend = "openai"
    url = None
    model = None
    #: environment variable holding the API key (openai: no key unless set)
    api_key_env = None
    temperature = 0.0
    max_tokens = 400
    seed = 0
    timeout_s = 120.0
    #: openai backend: "json_schema" (constrained decoding), "json_object" or "none"
    response_format = "json_schema"
    #: seconds between the decision and its first packet, or "measured"
    decision_delay = 2.0
    #: folder of cached answers ("" or None: no cache)
    cache_dir = "~/.cache/ssdwsn/llm"
    #: only replay cached answers; a prompt that is not cached is an error
    offline = False
    #: "raise" stops the run when the model fails; "skip" keeps the settings and counts it
    on_error = "raise"

    CALL_STATS = ("calls", "cache_hits", "errors", "input_tokens", "output_tokens")

    def _init_llm(self):
        if self.decision_delay != "measured" and not (isinstance(self.decision_delay, (int, float))
                                                      and self.decision_delay >= 0):
            raise ValueError("llm: decision_delay must be >= 0 seconds or \"measured\"")
        if self.on_error not in ("raise", "skip"):
            raise ValueError("llm: on_error must be \"raise\" or \"skip\"")
        if self.response_format not in ("json_schema", "json_object", "none"):
            raise ValueError("llm: response_format must be json_schema, json_object or none")
        if callable(self.backend):
            self._backend = _FunctionBackend(self, self.backend)
        elif self.backend in LLM_BACKENDS:
            self._backend = LLM_BACKENDS[self.backend](self)
        else:
            raise KeyError("llm: unknown backend %r (available: %s)"
                           % (self.backend, ", ".join(sorted(LLM_BACKENDS))))
        use_cache = self.cache_dir and self._backend.cacheable
        self._cache = ResponseCache(self.cache_dir) if use_cache else None
        if self.offline and self._cache is None:
            raise ValueError("llm: offline needs a cache_dir and a cacheable backend")

    def _ask(self, system, user):
        """The model's answer: ``(text, wall_s, cache_key, cached)``, or None after a
        skipped error. Simulated time does not advance during the call."""
        key = None
        if self._cache is not None:
            key = ResponseCache.key(self._backend.identity(), system, user)
            hit = self._cache.get(key)
            if hit is not None:
                self.stats["cache_hits"] += 1
                return hit["text"], hit.get("wall_s", 0.0), key, True
            if self.offline:
                raise LLMError("llm: answer %s is not cached and offline is set" % key[:12])
        t0 = time.perf_counter()
        try:
            text, usage = self._backend.complete(system, user, self.action_schema())
        except LLMError:
            self.stats["errors"] += 1
            if self.on_error == "raise":
                raise
            return None
        wall_s = time.perf_counter() - t0
        self.stats["calls"] += 1
        self.stats["wall_s"] += wall_s
        self.stats["input_tokens"] += int(usage.get("input_tokens") or 0)
        self.stats["output_tokens"] += int(usage.get("output_tokens") or 0)
        if self._cache is not None:
            self._cache.put(key, {"text": text, "wall_s": round(wall_s, 3), "usage": usage,
                                  "backend": self._backend.identity(), "system": system, "user": user})
        return text, round(wall_s, 3), key, False


# --------------------------------------------------------------------------
# the controller
# --------------------------------------------------------------------------
@register_controller("llm")
class LLMController(LLMClient, LinkQualityController):
    """A language model tunes the network every control_interval; routes are minimum ETX (docs/llm.md)."""

    # -- parameters (controller_params.llm; the model settings are in LLMClient) --
    control_interval = 60.0
    max_actions = 8
    #: largest number of nodes listed in the prompt (the most troubled first)
    prompt_nodes = 40
    objective = ("deliver as many data packets as possible, with as little energy and "
                 "control traffic as possible")
    #: the ranges a model may choose from (a CONFIG packet carries at most 65.535 s)
    min_report_interval = 5.0
    max_report_interval = 65.0
    min_beacon_interval = 5.0
    max_beacon_interval = 65.0
    max_node_cost = 10.0

    #: the actions a model may take: name -> help line for the prompt. A
    #: subclass adds one with an entry here and a method ``_act_<name>(action)``
    #: returning None when applied, or the reason it was rejected.
    ACTIONS = {
        "set_report_interval": '{"op": "set_report_interval", "node": N, "seconds": S}  '
                               'S in [{min_report_interval:g}, {max_report_interval:g}]. Longer saves '
                               'energy and control traffic; the controller then learns of changes later.',
        "set_beacon_interval": '{"op": "set_beacon_interval", "node": N, "seconds": S}  '
                               'S in [{min_beacon_interval:g}, {max_beacon_interval:g}]. Shorter repairs '
                               'the tree towards the sink faster, at more traffic.',
        "set_aggregator": '{"op": "set_aggregator", "node": N, "on": true|false}  '
                          'N merges the reports it forwards into fewer frames.',
        "set_node_cost": '{"op": "set_node_cost", "node": N, "factor": F}  F in [1, {max_node_cost:g}]. '
                         'Routes avoid nodes with a higher factor (e.g. low energy, unreliable); '
                         'installed routes through N are recomputed.',
        "reroute": '{"op": "reroute", "node": N}  N drops its routes; its next packets get new ones.',
    }

    def __init__(self, **params):
        super().__init__(**params)
        self._init_llm()
        for lo, hi in ((self.min_report_interval, self.max_report_interval),
                       (self.min_beacon_interval, self.max_beacon_interval)):
            if not ControllerAPI.MIN_PERIOD_S <= lo <= hi <= ControllerAPI.MAX_PERIOD_S:
                raise ValueError("llm: interval limits must satisfy %g <= min <= max <= %g s"
                                 % (ControllerAPI.MIN_PERIOD_S, ControllerAPI.MAX_PERIOD_S))

    # -- routing: minimum ETX, scaled by the model's node costs -------------------
    def on_start(self):
        super().on_start()
        self.node_cost = {}
        self.settings = {}          # what the model configured: node -> {prop: value}
        self.decisions = []         # one dict per decision (prompt hash, answer, outcome)
        self._pending = False
        self._win_reports, self._win_requests, self._win_lost = {}, {}, []
        self._win_start = 0.0
        self.stats = {k: 0 for k in ("decisions", "calls", "cache_hits", "parse_failures", "errors",
                                     "skipped", "applied", "rejected", "unchanged",
                                     "input_tokens", "output_tokens")}
        self.stats["wall_s"] = 0.0

    def link_cost(self, u, v):
        return super().link_cost(u, v) * self.node_cost.get(v, 1.0)

    def on_report(self, node):
        super().on_report(node)
        self._win_reports[node] = self._win_reports.get(node, 0) + 1

    def on_request(self, node, packet):
        self._win_requests[node] = self._win_requests.get(node, 0) + 1
        super().on_request(node, packet)

    def on_node_lost(self, node):
        super().on_node_lost(node)
        self._win_lost.append(node)
        self.node_cost.pop(node, None)

    # -- prompts --------------------------------------------------------------------
    def _fmt(self, s):
        """Fill the {parameter:g} fields of a help line (its JSON braces stay)."""
        return re.sub(r"\{(\w+):g\}", lambda m: "%g" % getattr(self, m.group(1)), s)

    def system_prompt(self):
        lines = [
            "You are the control plane of a software-defined wireless sensor network "
            "(SDN-WISE over IEEE 802.15.4). The routing engine installs minimum-ETX routes; "
            "every %g s you may tune the network." % self.control_interval,
            "Goal: %s." % self.objective,
            "Reply with one JSON object and nothing else: "
            '{"actions": [...], "reason": "<one short sentence>"}',
            "Actions (at most %d; [] when nothing should change):" % self.max_actions,
        ]
        lines += ["  " + self._fmt(h) for h in self.ACTIONS.values()]
        lines.append("Only nodes listed in the table may be named; sinks cannot be configured. "
                     "Actions that change a node travel in-band as CONFIG packets and can be lost.")
        return "\n".join(lines)

    def action_schema(self):
        """JSON schema of the answer (constrained decoding on servers that support it)."""
        return {"type": "object", "required": ["actions"], "properties": {
            "actions": {"type": "array", "maxItems": self.max_actions, "items": {
                "type": "object", "required": ["op", "node"], "properties": {
                    "op": {"type": "string", "enum": list(self.ACTIONS)},
                    "node": {"type": "integer"}, "seconds": {"type": "number"},
                    "on": {"type": "boolean"}, "factor": {"type": "number"}}}},
            "reason": {"type": "string"}}}

    def _configured(self, node, prop):
        return self.settings.get(node, {}).get(prop)

    def _upstream_prr(self, node):
        nv = self.view.node(node)
        best = 0.0
        for v in self.view.successors(node):
            w = self.view.node(v)
            if w is not None and nv.hops != NO_ROUTE and w.hops < nv.hops:
                best = max(best, self.view.prr(node, v))
        return best

    def node_rows(self):
        """One row per known sensor node: the facts the prompt lists, most troubled first."""
        now = self.sim.now
        p = self._net.cfg.protocol
        rows = []
        for i in self.view.sensor_nodes():
            nv = self.view.node(i)
            rp = self._configured(i, "report_interval") or p.report_interval
            age = now - nv.last_report if nv.last_report is not None else None
            up = self._upstream_prr(i)
            e = nv.energy_fraction
            reqs = self._win_requests.get(i, 0)
            trouble = ((age is not None and age > 2 * rp) * 4 + (up < 0.8) * 2 + (up < 0.5) * 2
                       + (e < 0.3) * 2 + (reqs > 0) + (1 - e))
            rows.append({"id": i, "hops": nv.hops if nv.hops != NO_ROUTE else None,
                         "energy_pct": round(100 * e), "report_s": rp,
                         "reports": self._win_reports.get(i, 0),
                         "age_s": None if age is None else round(age),
                         "requests": reqs, "up_prr": round(up, 2),
                         "neighbours": len(self.view.successors(i)),
                         "aggregator": bool(self._configured(i, "aggregator")),
                         "cost": self.node_cost.get(i, 1.0), "domain": nv.origin, "_trouble": trouble})
        rows.sort(key=lambda r: (-r["_trouble"], r["id"]))
        return rows

    def build_prompt(self):
        """The user message of a decision: the controller's view, as text."""
        now = self.sim.now
        win = now - self._win_start
        rows = self.node_rows()
        shown = rows[:self.prompt_nodes]
        energies = [r["energy_pct"] for r in rows]
        out = ["Time %.0f s. Your actions take effect about %s after this message."
               % (now, "a few seconds" if self.decision_delay == "measured" else "%g s" % self.decision_delay),
               "",
               "Network as the controller sees it (from node reports):"]
        n = len(self._net.controllers)
        if n == 1:
            out.append("  sinks %s; sensor nodes known %d" % (self.view.sinks(), len(rows)))
        else:
            mine = sum(1 for r in rows if r["domain"] == self.domain)
            out += ["  you are controller %d of %d and serve sinks %s; the other controllers serve the "
                    "other sinks" % (self.domain, n, self.connected_sinks()),
                    "  sensor nodes known %d: %d report to you, the others are shared by your peers "
                    "(column domain); actions on their nodes are carried out by them"
                    % (len(rows), mine)]
        out += [
               "  in the last %.0f s: %d reports, %d flow requests, nodes lost %s"
               % (win, sum(self._win_reports.get(r["id"], 0) for r in rows),
                  sum(self._win_requests.values()), sorted(self._win_lost) or "none"),
               "  routes installed so far: %d" % len(self.api.routes)]
        if energies:
            out.append("  battery: mean %d%%, lowest %d%%" % (sum(energies) / len(energies), min(energies)))
        if self.decisions:
            d = self.decisions[-1]
            out.append("  your previous decision (t=%.0f s): %d applied, %d rejected%s"
                       % (d["t"], len(d["applied"]), len(d["rejected"]),
                          "".join("; %s: %s" % (json.dumps(a, separators=(",", ":")), why)
                                  for a, why in d["rejected"][:3])))
        out += ["", "Nodes (most troubled first; %d of %d listed):" % (len(shown), len(rows)),
                "id hops energy_% report_s reports age_s requests up_prr neighbours aggregator cost"
                + (" domain" if n > 1 else "")]
        for r in shown:
            out.append("%d %s %d %g %d %s %d %.2f %d %d %g" % (
                r["id"], "-" if r["hops"] is None else r["hops"], r["energy_pct"], r["report_s"],
                r["reports"], "-" if r["age_s"] is None else r["age_s"], r["requests"], r["up_prr"],
                r["neighbours"], r["aggregator"], r["cost"]) + (" %d" % r["domain"] if n > 1 else ""))
        out += ["",
                "reports/requests: received in the last %.0f s; age_s: since the last report; "
                "up_prr: best predicted delivery ratio to a neighbour nearer the sink; "
                "cost: your routing factor." % win]
        return "\n".join(out)

    # -- the decision loop --------------------------------------------------------------
    def on_interval(self):
        super().on_interval()
        if self._pending:
            self.stats["skipped"] += 1
            return
        delay = 0.0 if self.decision_delay == "measured" else self.decision_delay
        if self.sim.now + delay >= self._net.cfg.sim_time:
            return                  # it could not take effect before the end of the run
        system, user = self.system_prompt(), self.build_prompt()
        self.stats["decisions"] += 1
        answer = self._ask(system, user)
        self._win_reports, self._win_requests, self._win_lost = {}, {}, []
        self._win_start = self.sim.now
        if answer is None:
            return
        text, wall_s, key, cached = answer
        actions = parse_actions(text)
        decision = {"t": self.sim.now, "key": key, "cached": cached, "answer": text,
                    "applied": [], "rejected": [], "unchanged": []}
        self.decisions.append(decision)
        if actions is None:
            self.stats["parse_failures"] += 1
            self._trace(decision)
            return
        if self.decision_delay == "measured":
            delay = wall_s
        self._pending = True
        self.sim.schedule(delay, self._apply, decision, actions)

    def _apply(self, decision, actions):
        self._pending = False
        for k, a in enumerate(actions):
            if k >= self.max_actions:
                why = "more than max_actions (%d)" % self.max_actions
            elif not isinstance(a, dict) or a.get("op") not in self.ACTIONS:
                why = "unknown op"
            else:
                why = getattr(self, "_act_" + a["op"])(a)
            if why is None:
                decision["applied"].append(a)
            elif why == "no change":
                decision["unchanged"].append(a)
            else:
                decision["rejected"].append((a, why))
        self.stats["applied"] += len(decision["applied"])
        self.stats["rejected"] += len(decision["rejected"])
        self.stats["unchanged"] += len(decision["unchanged"])
        self._trace(decision)

    def _trace(self, d):
        tr = self._net.tracer
        if tr is not None:
            tr.write("llm_decision", key=d["key"], cached=d["cached"], applied=d["applied"],
                     rejected=[[a, why] for a, why in d["rejected"]], answer=d["answer"][:2000])

    # -- actions: None when applied, otherwise the reason ---------------------------------
    def _node(self, a):
        n = a.get("node")
        if isinstance(n, bool) or not isinstance(n, (int, float)) or n != int(n):
            return None, "node must be an integer id"
        nv = self.view.node(int(n))
        if nv is None:
            return None, "unknown node"
        if nv.is_sink:
            return None, "sinks cannot be configured"
        return int(n), None

    def _number(self, a, field, lo, hi):
        x = a.get(field)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x:
            return None, "%s must be a number" % field
        if not lo <= x <= hi:
            return None, "%s out of range [%g, %g]" % (field, lo, hi)
        return float(x), None

    def _set(self, a, prop, field, lo, hi, send):
        n, why = self._node(a)
        if why:
            return why
        x, why = self._number(a, field, lo, hi)
        if why:
            return why
        if self._configured(n, prop) == x:
            return "no change"
        send(n, x)
        self.settings.setdefault(n, {})[prop] = x
        return None

    def _act_set_report_interval(self, a):
        return self._set(a, "report_interval", "seconds", self.min_report_interval,
                         self.max_report_interval, self.api.set_report_interval)

    def _act_set_beacon_interval(self, a):
        return self._set(a, "beacon_interval", "seconds", self.min_beacon_interval,
                         self.max_beacon_interval, self.api.set_beacon_interval)

    def _act_set_aggregator(self, a):
        n, why = self._node(a)
        if why:
            return why
        on = a.get("on")
        if not isinstance(on, bool):
            return "on must be true or false"
        if bool(self._configured(n, "aggregator")) == on:
            return "no change"
        self.api.set_aggregator(n, on)
        self.settings.setdefault(n, {})["aggregator"] = on
        return None

    def _act_set_node_cost(self, a):
        n, why = self._node(a)
        if why:
            return why
        f, why = self._number(a, "factor", 1.0, self.max_node_cost)
        if why:
            return why
        if self.node_cost.get(n, 1.0) == f:
            return "no change"
        self.node_cost[n] = f
        for key, path in list(self.api.routes.items()):
            if n in path[1:-1]:
                route = self.compute_route(path[0], path[-1])
                if route and len(route) >= 2 and route != path:
                    self.api.install_path(route)
        return None

    def _act_reroute(self, a):
        n, why = self._node(a)
        if why:
            return why
        self.api.remove_rule(n)
        return None

    # -- results ----------------------------------------------------------------------------
    def extra_metrics(self):
        s = self.stats
        return {"llm_decisions": s["decisions"], "llm_calls": s["calls"], "llm_cache_hits": s["cache_hits"],
                "llm_parse_failures": s["parse_failures"], "llm_errors": s["errors"],
                "llm_skipped": s["skipped"], "llm_actions_applied": s["applied"],
                "llm_actions_rejected": s["rejected"], "llm_actions_unchanged": s["unchanged"],
                "llm_input_tokens": s["input_tokens"], "llm_output_tokens": s["output_tokens"],
                "llm_wall_s": round(s["wall_s"], 3)}
