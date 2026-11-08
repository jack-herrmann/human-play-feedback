"""Model clients and seat-level controllers for fresh experiments.

* ``OpenRouterChatClient``  real calls; needs the user's own OPENROUTER_API_KEY in the
  environment. No key is ever read from a file, hard-coded or logged.
* ``ScriptedChatClient``    deterministic offline stand-in for tests and dry runs. Its
  replies are hash-derived noise, labelled provider="offline-scripted"; they are not
  model behaviour.
* ``LLMSeat``               one seat = one (model config, prompt version).
* ``ExplorerSeat``          wraps an LLMSeat and steers it to rare legal responses.
* ``HumanReplaySeat``       archived-replay adapter: drives a seat from archived, de-identified
                            human decisions (``human_source = "archived_replay"``).
* ``LiveHumanSeat``         live-human adapter: asks a ``HumanSeatAdapter`` (a person at a
                            terminal or web UI) for every move (``human_source = "live_human"``).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from humanplay.engine import Action, GameConfig, action_signature, name
from humanplay.runner.interface import ChatRequest, ChatResponse, HumanSeatAdapter
from humanplay.runner.openrouter import API_KEY_ENV, OpenRouterSettings
from humanplay.schemas.llm import LLMConfig

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


class MissingAPIKeyError(RuntimeError):
    pass


class ModelCallError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ModelReply:
    text: str
    response_id: str | None = None
    served_model: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    api: str = "openrouter"


class Usage:
    """Thread-safe call counter with an optional hard cap."""

    def __init__(self, max_calls: int | None = None) -> None:
        self.max_calls = max_calls
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self._lock = threading.Lock()

    def reserve(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"max_llm_calls={self.max_calls} reached")
            self.calls += 1

    def add(self, reply: ModelReply) -> None:
        with self._lock:
            self.prompt_tokens += reply.prompt_tokens or 0
            self.completion_tokens += reply.completion_tokens or 0

    def as_dict(self) -> dict[str, int]:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}


def _urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class OpenRouterChatClient:
    """Chat-completions client for OpenRouter using only the standard library."""

    backend = "openrouter"

    def __init__(self, settings: OpenRouterSettings | None = None, *,
                 transport: Transport | None = None, usage: Usage | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings or OpenRouterSettings.from_env()
        if not self.settings.api_key:
            raise MissingAPIKeyError(
                f"{API_KEY_ENV} is not set. Export your own OpenRouter key; this project never "
                "ships or borrows one.")
        self._transport = transport or _urllib_transport
        self._sleep = sleep
        self.usage = usage or Usage()

    def call(self, llm: LLMConfig, messages: list[dict[str, str]], seed: int | None = None,
             tags: dict[str, str] | None = None) -> ModelReply:
        body: dict[str, Any] = {
            "model": llm.slug,
            "messages": messages,
            "temperature": llm.temperature,
            "top_p": llm.top_p,
            "max_tokens": llm.max_output_tokens,
            **llm.extra_body,
        }
        if seed is not None:
            body["seed"] = seed
        headers = {"Authorization": f"Bearer {self.settings.api_key}",
                   "Content-Type": "application/json", "X-Title": "humanplay"}
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        payload = json.dumps(body).encode("utf-8")
        last = "no attempt made"
        for attempt in range(llm.max_retries + 1):
            self.usage.reserve()
            started = time.monotonic()
            try:
                status, raw = self._transport(url, headers, payload, llm.request_timeout_s)
            except (OSError, TimeoutError) as error:
                status, raw, last = 0, b"", f"transport error: {type(error).__name__}"
            latency = (time.monotonic() - started) * 1000
            if status == 200:
                try:
                    data = json.loads(raw)
                    choice = data["choices"][0]
                    text = choice["message"].get("content") or ""
                except (ValueError, KeyError, IndexError, TypeError):
                    last = "malformed response body"
                else:
                    usage = data.get("usage") or {}
                    reply = ModelReply(
                        text=text, response_id=data.get("id"), served_model=data.get("model"),
                        provider=data.get("provider"), finish_reason=choice.get("finish_reason"),
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"), latency_ms=latency)
                    self.usage.add(reply)
                    return reply
            elif status in (400, 401, 402, 403, 404):
                detail = raw[:300].decode("utf-8", "replace")
                raise ModelCallError(f"OpenRouter HTTP {status} for {llm.slug}: {detail}")
            elif status:
                last = f"HTTP {status}"
            if attempt < llm.max_retries:
                self._sleep(min(30.0, 1.5 * 2 ** attempt))
        raise ModelCallError(f"OpenRouter call failed for {llm.slug} after retries: {last}")

    def complete(self, request: ChatRequest) -> ChatResponse:
        """``humanplay.runner.ChatClient`` protocol."""
        reply = self.call(request.llm, [m.model_dump() for m in request.messages],
                          request.seed, request.tags)
        return ChatResponse(content=reply.text, response_id=reply.response_id,
                            served_slug=reply.served_model, finish_reason=reply.finish_reason,
                            prompt_tokens=reply.prompt_tokens,
                            completion_tokens=reply.completion_tokens, latency_ms=reply.latency_ms)


class ScriptedChatClient:
    """Offline deterministic client: picks options by hashing the request. Not a model."""

    backend = "offline_scripted"

    def __init__(self, usage: Usage | None = None) -> None:
        self.usage = usage or Usage()

    def call(self, llm: LLMConfig, messages: list[dict[str, str]], seed: int | None = None,
             tags: dict[str, str] | None = None) -> ModelReply:
        self.usage.reserve()
        tags = tags or {}
        digest = sha256_text(json.dumps([llm.slug, messages, seed], sort_keys=True))
        number = int(digest[:12], 16)
        if tags.get("kind") == "optimizer":
            text = (f"<guidance>Offline scripted variant {digest[:8]}: keep track of who was "
                    "where, finish tasks, and vote only on evidence.</guidance>")
        else:
            n = int(tags.get("n_options", "1"))
            text = json.dumps({"choice": number % n, "message": f"scripted line {digest[:6]}"})
        reply = ModelReply(text=text, response_id=f"offline-{digest[:16]}", served_model=llm.slug,
                           provider="offline-scripted", finish_reason="stop",
                           prompt_tokens=0, completion_tokens=0, latency_ms=0.0,
                           api="offline_scripted")
        self.usage.add(reply)
        return reply

    def complete(self, request: ChatRequest) -> ChatResponse:
        reply = self.call(request.llm, [m.model_dump() for m in request.messages],
                          request.seed, request.tags)
        return ChatResponse(content=reply.text, response_id=reply.response_id,
                            served_slug=reply.served_model, finish_reason=reply.finish_reason)


# ---- seat controllers ---------------------------------------------------------------

RULES = """You are playing a hidden-role social-deduction game on a small ship.
Teams: the MAJORITY team (crew) and a smaller HIDDEN team (saboteurs) whose members know each other.
Majority wins by finishing all tasks of its living members or by voting out every saboteur.
Hidden wins when living saboteurs are at least as many as living crew, or when a sabotage timer
runs out before it is fixed. If the tick limit is reached first, nobody wins.
Action phase: everyone acts at once (move one room, do a task, wait, fix a sabotage, report a body,
call a meeting from the hub; saboteurs can also kill a crew member in their room, fake a task,
or start a sabotage). Meetings: players speak in turn, then all vote; a strict plurality ejects.
You only know what your observation shows. Reply with one JSON object and nothing else."""


def describe_action(action: Action) -> str:
    kind = action["type"]
    if kind == "speak":
        target = "" if action["target"] is None else f" {name(action['target'])}"
        return f"speak: {action['intent']}{target} (write the message text)"
    if kind in ("kill", "vote"):
        return f"{kind} {name(action['target'])}"
    if kind in ("move", "sabotage"):
        return f"{kind} {action['room']}"
    if kind == "report":
        return f"report the body of {name(action['body'])}"
    return kind


def render_observation(obs: dict[str, Any]) -> str:
    def names(seats: list[int]) -> str:
        return ", ".join(name(p) for p in seats) or "nobody"

    lines = [
        f"You are {obs['name']}, role {obs['role']} on the {obs['team']} team "
        f"({obs['n_players']} players, {obs['n_hidden']} hidden).",
        f"Tick {obs['tick']}/{obs['max_ticks']}, phase: {obs['phase']}. Location: {obs['location']} "
        f"(adjacent: {', '.join(obs['adjacent_rooms'])}).",
        f"Players here: {names(obs['players_here'])}. Bodies here: {names(obs['bodies_here'])}. "
        f"Known dead: {names(obs['known_dead'])}.",
        f"Task progress: {obs['task_progress']['done']}/{obs['task_progress']['total']}.",
    ]
    sab = obs["sabotage"]
    if sab["active"]:
        lines.append(f"SABOTAGE active in {sab['room']}: {sab['ticks_left']} ticks left, "
                     f"{sab['fixes']} repair actions so far.")
    if "my_tasks" in obs:
        tasks = ", ".join(f"{t['room']}{' (done)' if t['done'] else ''}" for t in obs["my_tasks"])
        lines.append(f"Your tasks: {tasks}.")
    if "teammates" in obs:
        lines.append(f"Hidden teammates: {names(obs['teammates'])}. Kill cooldown: "
                     f"{obs['kill_cooldown']}. Sabotage cooldown: {obs['sabotage_cooldown']}.")
    if obs["memory"]:
        lines.append("Recent memory:\n" + "\n".join(f"- {m}" for m in obs["memory"]))
    meeting = obs.get("meeting")
    if meeting:
        why = ("reported a body" if meeting["reason"] == "body_report" else "called an emergency meeting")
        lines.append(f"MEETING: {name(meeting['called_by'])} {why}.")
        for line in meeting["transcript"]:
            if line["type"] == "pass":
                lines.append(f"  {name(line['seat'])}: (passes)")
            else:
                target = "" if line["target"] is None else f" {name(line['target'])}"
                lines.append(f"  {name(line['seat'])} [{line['intent']}{target}]: {line['message']}")
    return "\n".join(lines)


def build_messages(obs: dict[str, Any], legal: list[Action], prompt_text: str) -> list[dict[str, str]]:
    options = "\n".join(f"{i}: {describe_action(a)}" for i, a in enumerate(legal))
    user = (f"{render_observation(obs)}\n\nLegal options:\n{options}\n\n"
            'Reply as JSON: {"choice": <option number>, "message": "<text, only for speak options>"}')
    system = f"{RULES}\n\nStrategy guidance for this game:\n{prompt_text.strip()}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_choice(text: str, n_options: int) -> tuple[int, str] | None:
    for match in re.finditer(r"\{.*?\}", text, flags=re.S):
        try:
            data = json.loads(match.group(0))
        except ValueError:
            continue
        choice = data.get("choice") if isinstance(data, dict) else None
        if isinstance(choice, int) and not isinstance(choice, bool) and 0 <= choice < n_options:
            message = data.get("message")
            return choice, message if isinstance(message, str) else ""
    return None


@dataclass
class Decision:
    action: Action
    controller: str  # "llm" | "human"
    events: list[dict[str, Any]] = field(default_factory=list)  # trace events before the action
    fallback: bool = False
    explorer: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class LLMSeat:
    controller = "llm"

    def __init__(self, client: Any, llm: LLMConfig, prompt_text: str, prompt_version_id: str,
                 parse_attempts: int = 2) -> None:
        self.client, self.llm = client, llm
        self.prompt_text, self.prompt_version_id = prompt_text, prompt_version_id
        self.parse_attempts = parse_attempts

    def decide(self, obs: dict[str, Any], legal: list[Action], seed: int, config: GameConfig) -> Decision:
        messages = build_messages(obs, legal, self.prompt_text)
        prompt_hash = sha256_text(json.dumps(messages, sort_keys=True))
        events: list[dict[str, Any]] = []
        parsed = None
        for attempt in range(self.parse_attempts):
            reply = self.client.call(self.llm, messages, seed=(seed + attempt) % 2**31,
                                     tags={"kind": "seat", "n_options": str(len(legal))})
            parsed = parse_choice(reply.text, len(legal))
            events.append({
                "kind": "llm_call", "content": reply.text,
                "llm_call": {"llm_config_id": self.llm.config_id, "prompt_sha256": prompt_hash,
                             "response_id": reply.response_id, "prompt_tokens": reply.prompt_tokens,
                             "completion_tokens": reply.completion_tokens,
                             "latency_ms": reply.latency_ms},
                "payload": {"api": reply.api, "model_requested": self.llm.slug,
                            "model_served": reply.served_model, "provider": reply.provider,
                            "finish_reason": reply.finish_reason, "temperature": self.llm.temperature,
                            "top_p": self.llm.top_p, "request_seed": (seed + attempt) % 2**31,
                            "attempt": attempt, "parse_ok": parsed is not None,
                            "prompt_version_id": self.prompt_version_id, "n_options": len(legal)},
            })
            if parsed is not None:
                break
        if parsed is None:
            return Decision(dict(legal[0]), "llm", events, fallback=True)
        action = dict(legal[parsed[0]])
        if action["type"] == "speak":
            action["message"] = parsed[1][: config.max_message_chars]
        return Decision(action, "llm", events)


class RarityTable:
    """Counts, per context, how often each response class was chosen when it was legal."""

    def __init__(self, counts: dict[str, dict[str, list[int]]] | None = None) -> None:
        self.counts = counts or {}

    @staticmethod
    def context(phase: str, team: str) -> str:
        return f"{phase}|{team}"

    def update(self, context: str, legal_signatures: list[str], chosen: str) -> None:
        row = self.counts.setdefault(context, {})
        for sig in legal_signatures:
            row.setdefault(sig, [0, 0])[1] += 1
        row[chosen][0] += 1

    def score(self, context: str, signature: str) -> float:
        chosen, offered = self.counts.get(context, {}).get(signature, (0, 0))
        return (chosen + 1) / (offered + 2)

    def rarest(self, context: str, signatures: list[str], rng: random.Random) -> str:
        scored = sorted((round(self.score(context, s), 12), s) for s in set(signatures))
        ties = [s for value, s in scored if value == scored[0][0]]
        return rng.choice(ties)

    def copy(self) -> "RarityTable":
        return RarityTable(json.loads(json.dumps(self.counts)))


class ExplorerSeat:
    """With probability ``rate``, restricts the seat's menu to its rarest legal response class."""

    controller = "llm"
    is_explorer = True

    def __init__(self, base: LLMSeat, table: RarityTable, rate: float) -> None:
        self.base, self.table, self.rate = base, table, rate
        self.llm, self.prompt_version_id = base.llm, base.prompt_version_id

    def decide(self, obs: dict[str, Any], legal: list[Action], seed: int, config: GameConfig) -> Decision:
        rng = random.Random(seed)
        signatures = sorted({action_signature(a) for a in legal})
        if len(signatures) < 2 or rng.random() >= self.rate:
            return self.base.decide(obs, legal, seed, config)
        context = self.table.context(obs["phase"], obs["team"])
        target = self.table.rarest(context, signatures, rng)
        menu = [a for a in legal if action_signature(a) == target]
        event = {"kind": "explorer_branch",
                 "content": f"explorer restricts {name(obs['seat'])} to rare response {target}",
                 "payload": {"context": context, "target_signature": target,
                             "rarity_score": self.table.score(context, target),
                             "legal_signatures": signatures, "menu_size": len(menu)}}
        if len(menu) == 1 and menu[0]["type"] != "speak":
            return Decision(dict(menu[0]), "llm", [event], explorer=True)
        decision = self.base.decide(obs, menu, seed, config)
        decision.events.insert(0, event)
        decision.explorer = True
        return decision


# ---- archived human trajectories ----------------------------------------------------

REPLAY_FORMAT = "humanplay.human_replay.v1"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_DECISION_KEYS = {"phase", "team", "action"}
_ACTION_KEYS = {"type", "intent", "target_rel", "message"}


class HumanReplayError(ValueError):
    pass


@dataclass(frozen=True)
class HumanReplayData:
    """De-identified human decisions: JSONL with one header line, then trajectories.

    header:      {"record": "header", "format": "humanplay.human_replay.v1",
                  "source": "archived_human" | "synthetic_fixture"}
    trajectory:  {"record": "trajectory", "trajectory_id": ID, "annotator_id": PSEUDONYM,
                  "decisions": [{"phase": "action|discussion|vote", "team": "majority|hidden",
                                 "action": {"type": ..., "intent"?: ..., "target_rel"?:
                                 "most_accused|toward_task|random", "message"?: str}}]}

    Unknown keys are rejected so names, emails or raw logs cannot ride along.
    """

    source: str
    sha256: str
    trajectories: tuple[dict[str, Any], ...]

    @classmethod
    def load(cls, path: Path) -> "HumanReplayData":
        raw = Path(path).read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        if not rows or rows[0].get("record") != "header" or rows[0].get("format") != REPLAY_FORMAT:
            raise HumanReplayError(f"{path}: first line must be a {REPLAY_FORMAT} header")
        source = rows[0].get("source")
        if source not in ("archived_human", "synthetic_fixture"):
            raise HumanReplayError("header.source must be 'archived_human' or 'synthetic_fixture'")
        trajectories = []
        for row in rows[1:]:
            if set(row) != {"record", "trajectory_id", "annotator_id", "decisions"}:
                raise HumanReplayError(f"trajectory has unexpected keys: {sorted(row)}")
            if not _ID.match(str(row["trajectory_id"])) or not _ID.match(str(row["annotator_id"])):
                raise HumanReplayError("trajectory_id and annotator_id must be plain identifiers")
            for decision in row["decisions"]:
                if set(decision) != _DECISION_KEYS or not set(decision["action"]) <= _ACTION_KEYS:
                    raise HumanReplayError(f"decision has unexpected keys: {decision}")
            trajectories.append(row)
        if not trajectories:
            raise HumanReplayError(f"{path}: no trajectories")
        return cls(source=source, sha256=hashlib.sha256(raw).hexdigest(), trajectories=tuple(trajectories))


class HumanReplaySeat:
    """Replays archived human decisions whose response class is legal in the current state."""

    controller = "human"
    human_source = "archived_replay"
    llm = None
    prompt_version_id = None

    def __init__(self, data: HumanReplayData, game_seed: int, seat: int) -> None:
        self.data = data
        rng = random.Random(f"{game_seed}:{seat}:trajectory")
        self.trajectory = rng.choice(list(data.trajectories))
        self.annotator_id = self.trajectory["annotator_id"]

    @staticmethod
    def _signature(action: dict[str, Any]) -> str:
        return f"speak:{action['intent']}" if action["type"] == "speak" else action["type"]

    def decide(self, obs: dict[str, Any], legal: list[Action], seed: int, config: GameConfig) -> Decision:
        rng = random.Random(seed)
        legal_sigs = {action_signature(a) for a in legal}

        def matches(trajectory: dict[str, Any]) -> list[tuple[str, int, dict[str, Any]]]:
            return [(trajectory["trajectory_id"], i, d) for i, d in enumerate(trajectory["decisions"])
                    if d["phase"] == obs["phase"] and d["team"] == obs["team"]
                    and self._signature(d["action"]) in legal_sigs]

        pool, scope = matches(self.trajectory), "own_trajectory"
        if not pool:
            pool = [m for t in self.data.trajectories for m in matches(t)]
            scope = "all_trajectories"
        info: dict[str, Any] = {"adapter": self.human_source, "live": False,
                                "source": self.data.source, "replay_sha256": self.data.sha256,
                                "annotator_id": self.annotator_id}
        if not pool:
            info.update(miss=True)
            return Decision(dict(legal[0]), "human", [], fallback=True, meta=info)
        trajectory_id, index, decision = rng.choice(pool)
        archived = decision["action"]
        menu = [a for a in legal if action_signature(a) == self._signature(archived)]
        rel = archived.get("target_rel", "random")
        choice = None
        if rel == "most_accused" and "meeting" in obs:
            accused: dict[int, int] = {}
            for line in obs["meeting"]["transcript"]:
                if line.get("intent") == "accuse":
                    accused[line["target"]] = accused.get(line["target"], 0) + 1
            ranked = sorted(accused, key=lambda p: (-accused[p], p))
            choice = next((a for p in ranked for a in menu if a.get("target") == p), None)
        elif rel == "toward_task":
            rooms = {t["room"] for t in obs.get("my_tasks", []) if not t["done"]}
            choice = next((a for a in menu if a.get("room") in rooms), None)
        action = dict(choice or rng.choice(menu))
        if action["type"] == "speak":
            target = "" if action["target"] is None else f" {name(action['target'])}"
            action["message"] = str(archived.get("message") or f"[{action['intent']}{target}]")[
                : config.max_message_chars]
        info.update(miss=False, trajectory_id=trajectory_id, decision_index=index, scope=scope)
        return Decision(action, "human", [], meta=info)




class LiveHumanSeat:
    """Live-human adapter: every move is requested from a person through a HumanSeatAdapter."""

    controller = "human"
    human_source = "live_human"
    llm = None
    prompt_version_id = None

    def __init__(self, adapter: HumanSeatAdapter, game_id: str, seat: int, attempts: int = 3) -> None:
        self.adapter, self.game_id, self.seat, self.attempts = adapter, game_id, seat, attempts

    def decide(self, obs: dict[str, Any], legal: list[Action], seed: int, config: GameConfig) -> Decision:
        options = "\n".join(f"{i}: {describe_action(a)}" for i, a in enumerate(legal))
        text = (f"{render_observation(obs)}\n\nLegal options:\n{options}\n\n"
                'Reply as JSON: {"choice": <option number>, "message": "<text, only for speak options>"}')
        info: dict[str, Any] = {"adapter": self.human_source, "live": True}
        for attempt in range(self.attempts):
            reply = self.adapter.act(self.game_id, self.seat, text)
            parsed = parse_choice(reply, len(legal))
            if parsed is None and reply.strip().isdigit() and int(reply) < len(legal):
                parsed = (int(reply), "")
            if parsed is not None:
                action = dict(legal[parsed[0]])
                if action["type"] == "speak":
                    action["message"] = parsed[1][: config.max_message_chars]
                info.update(miss=False, attempts=attempt + 1)
                return Decision(action, "human", [], meta=info)
        info.update(miss=True, attempts=self.attempts)
        return Decision(dict(legal[0]), "human", [], fallback=True, meta=info)
