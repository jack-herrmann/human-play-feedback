"""Deterministic local engine for the social-deduction game used by fresh experiments.

Two teams: a ``majority`` team (role ``crew``) and a smaller ``hidden`` team (role
``saboteur``) whose membership is known only to its own members.

* majority wins when every task of its living members is done, or every hidden player
  has been voted out;
* hidden wins when living hidden >= living majority, or when a sabotage timer runs out
  (a lethal sabotage is a real hidden win);
* reaching ``max_ticks`` ends the game with no winner (``winner is None``): the game is
  unresolved. ``timeout_winner`` can award it to a team for rule experiments; the
  experiment runner never sets it.

The game alternates between an ``action`` phase (all living seats act simultaneously,
one tick per step), and meetings (``discussion``: one speaker per step, then ``vote``:
all living seats at once). The engine has no randomness after set-up, so a game is
fully determined by ``(GameConfig, seed, submitted actions)`` and any state can be
snapshotted, hashed and resumed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any

MAJORITY = "majority"
HIDDEN = "hidden"
ROLE_OF_TEAM = {MAJORITY: "crew", HIDDEN: "saboteur"}
SPEAK_INTENTS = ("accuse", "defend", "question", "claim")

Action = dict[str, Any]

DEFAULT_ROOMS: dict[str, tuple[str, ...]] = {
    "hub": ("lab", "storage", "bridge"),
    "lab": ("hub", "reactor", "bridge"),
    "storage": ("hub", "engine"),
    "bridge": ("hub", "lab"),
    "reactor": ("lab", "engine"),
    "engine": ("storage", "reactor"),
}


class IllegalAction(ValueError):
    """Raised when a submitted action is not in the seat's legal set."""


@dataclass(frozen=True)
class GameConfig:
    n_players: int = 7
    n_hidden: int = 2
    tasks_per_player: int = 3
    kill_cooldown: int = 3
    sabotage_timer: int = 8
    sabotage_cooldown: int = 8
    sabotage_fix_required: int = 2
    sabotage_rooms: tuple[str, ...] = ("reactor", "bridge")
    emergency_meetings_per_player: int = 1
    discussion_rounds: int = 2
    max_ticks: int = 40
    max_message_chars: int = 280
    timeout_winner: str | None = None
    rooms: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_ROOMS))

    def __post_init__(self) -> None:
        if self.n_hidden < 1 or 2 * self.n_hidden >= self.n_players:
            raise ValueError("the hidden team must be a non-empty strict minority")
        if self.timeout_winner not in (None, MAJORITY, HIDDEN):
            raise ValueError("timeout_winner must be None, 'majority' or 'hidden'")
        if "hub" not in self.rooms:
            raise ValueError("the map needs a 'hub' room")
        for room, adjacent in self.rooms.items():
            for other in adjacent:
                if room not in self.rooms.get(other, ()):
                    raise ValueError(f"map edge {room}-{other} is not symmetric")
        for room in self.sabotage_rooms:
            if room not in self.rooms:
                raise ValueError(f"unknown sabotage room {room!r}")
        if min(self.tasks_per_player, self.sabotage_timer, self.sabotage_fix_required,
               self.discussion_rounds, self.max_ticks) < 1:
            raise ValueError("counts and timers must be >= 1")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameConfig":
        data = dict(data)
        if "rooms" in data:
            data["rooms"] = {k: tuple(v) for k, v in data["rooms"].items()}
        if "sabotage_rooms" in data:
            data["sabotage_rooms"] = tuple(data["sabotage_rooms"])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["rooms"] = {k: list(v) for k, v in self.rooms.items()}
        out["sabotage_rooms"] = list(self.sabotage_rooms)
        return out


def name(seat: int) -> str:
    return f"P{seat}"


def action_signature(action: Action) -> str:
    """Coarse response class of an action (used for rarity statistics)."""
    kind = action["type"]
    return f"speak:{action['intent']}" if kind == "speak" else kind


def canonical(action: Action) -> Action:
    """The action without free text (legal-set identity)."""
    return {k: v for k, v in action.items() if k != "message"}


class Game:
    def __init__(self, config: GameConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        rng = random.Random(seed)
        n = config.n_players
        hidden = set(rng.sample(range(n), config.n_hidden))
        task_rooms = sorted(r for r in config.rooms if r != "hub")
        tasks: list[list[dict[str, Any]]] = []
        for seat in range(n):
            if seat in hidden:
                tasks.append([])
            else:
                tasks.append([{"room": rng.choice(task_rooms), "done": False}
                              for _ in range(config.tasks_per_player)])
        self.s: dict[str, Any] = {
            "tick": 0,
            "phase": "action",
            "team": [HIDDEN if seat in hidden else MAJORITY for seat in range(n)],
            "alive": [True] * n,
            "public_dead": [],
            "location": ["hub"] * n,
            "tasks": tasks,
            "kill_cd": [config.kill_cooldown if seat in hidden else 0 for seat in range(n)],
            "sab": {"active": False, "room": None, "ticks_left": 0, "fixes": 0},
            "sab_cd": config.sabotage_cooldown // 2,
            "bodies": [],
            "meetings_left": [config.emergency_meetings_per_player] * n,
            "meeting": None,
            "meeting_count": 0,
            "memory": [[] for _ in range(n)],
            "winner": None,
            "end_reason": None,
        }

    # ---- persistence -------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {"seed": self.seed, "state": copy.deepcopy(self.s)}

    @classmethod
    def from_snapshot(cls, config: GameConfig, snap: dict[str, Any]) -> "Game":
        game = cls.__new__(cls)
        game.config = config
        game.seed = snap["seed"]
        game.s = copy.deepcopy(snap["state"])
        return game

    def state_hash(self) -> str:
        blob = json.dumps({"config": self.config.to_dict(), **self.snapshot()}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # ---- queries -----------------------------------------------------------------
    @property
    def is_over(self) -> bool:
        return self.s["phase"] == "over"

    @property
    def winner(self) -> str | None:
        return self.s["winner"]

    @property
    def end_reason(self) -> str | None:
        return self.s["end_reason"]

    @property
    def phase(self) -> str:
        return self.s["phase"]

    @property
    def tick(self) -> int:
        return self.s["tick"]

    def team(self, seat: int) -> str:
        return self.s["team"][seat]

    def living(self, team: str | None = None) -> list[int]:
        return [i for i, alive in enumerate(self.s["alive"])
                if alive and (team is None or self.s["team"][i] == team)]

    def task_progress(self) -> tuple[int, int]:
        done = total = 0
        for seat in self.living(MAJORITY):
            for task in self.s["tasks"][seat]:
                total += 1
                done += task["done"]
        return done, total

    def to_act(self) -> list[int]:
        phase = self.s["phase"]
        if phase == "over":
            return []
        if phase == "discussion":
            meeting = self.s["meeting"]
            return [meeting["order"][meeting["cursor"] % len(meeting["order"])]]
        return self.living()

    def legal_actions(self, seat: int) -> list[Action]:
        s, cfg = self.s, self.config
        if seat not in self.to_act():
            return []
        if s["phase"] == "discussion":
            acts: list[Action] = [{"type": "pass"}]
            others = [p for p in self.living() if p != seat]
            for intent in ("accuse", "question"):
                acts += [{"type": "speak", "intent": intent, "target": p} for p in others]
            acts += [{"type": "speak", "intent": "defend", "target": p} for p in self.living()]
            acts.append({"type": "speak", "intent": "claim", "target": None})
            return acts
        if s["phase"] == "vote":
            return [{"type": "vote_skip"}] + [
                {"type": "vote", "target": p} for p in self.living() if p != seat]
        here = s["location"][seat]
        acts = [{"type": "wait"}]
        acts += [{"type": "move", "room": room} for room in cfg.rooms[here]]
        sab = s["sab"]
        if s["team"][seat] == MAJORITY:
            if any(t["room"] == here and not t["done"] for t in s["tasks"][seat]):
                acts.append({"type": "do_task"})
        else:
            acts.append({"type": "fake_task"})
            if s["kill_cd"][seat] == 0:
                acts += [{"type": "kill", "target": p} for p in self.living(MAJORITY)
                         if s["location"][p] == here]
            if not sab["active"] and s["sab_cd"] == 0:
                acts += [{"type": "sabotage", "room": room} for room in cfg.sabotage_rooms]
        if sab["active"] and sab["room"] == here:
            acts.append({"type": "fix_sabotage"})
        acts += [{"type": "report", "body": b["seat"]} for b in s["bodies"] if b["room"] == here]
        if here == "hub" and s["meetings_left"][seat] > 0 and not sab["active"]:
            acts.append({"type": "call_meeting"})
        return acts

    def is_legal(self, seat: int, action: Action) -> bool:
        if not isinstance(action, dict) or "type" not in action:
            return False
        if action["type"] == "speak":
            message = action.get("message", "")
            if not isinstance(message, str) or len(message) > self.config.max_message_chars:
                return False
        elif "message" in action:
            return False
        return canonical(action) in self.legal_actions(seat)

    def observe(self, seat: int, memory_items: int = 12) -> dict[str, Any]:
        s = self.s
        here = s["location"][seat]
        done, total = self.task_progress()
        team = s["team"][seat]
        obs: dict[str, Any] = {
            "seat": seat,
            "name": name(seat),
            "role": ROLE_OF_TEAM[team],
            "team": team,
            "n_players": self.config.n_players,
            "n_hidden": self.config.n_hidden,
            "tick": s["tick"],
            "max_ticks": self.config.max_ticks,
            "phase": s["phase"],
            "alive": s["alive"][seat],
            "location": here,
            "adjacent_rooms": list(self.config.rooms[here]),
            "players_here": [p for p in self.living() if p != seat and s["location"][p] == here],
            "bodies_here": [b["seat"] for b in s["bodies"] if b["room"] == here],
            "known_dead": list(s["public_dead"]),
            "task_progress": {"done": done, "total": total},
            "sabotage": dict(s["sab"]) if s["sab"]["active"] else {"active": False},
            "emergency_meetings_left": s["meetings_left"][seat],
            "memory": list(s["memory"][seat][-memory_items:]),
        }
        if team == MAJORITY:
            obs["my_tasks"] = [dict(t) for t in s["tasks"][seat]]
        else:
            obs["teammates"] = [p for p, t in enumerate(s["team"]) if t == HIDDEN and p != seat]
            obs["kill_cooldown"] = s["kill_cd"][seat]
            obs["sabotage_cooldown"] = s["sab_cd"]
        if s["meeting"] is not None:
            meeting = s["meeting"]
            obs["meeting"] = {
                "called_by": meeting["caller"],
                "reason": meeting["reason"],
                "body": meeting["body"],
                "transcript": [dict(line) for line in meeting["transcript"]],
            }
        return obs

    # ---- transitions -------------------------------------------------------------
    def step(self, actions: dict[int, Action]) -> list[dict[str, Any]]:
        """Apply one action for every seat in ``to_act()``; returns engine events."""
        if self.is_over:
            raise IllegalAction("the game is over")
        expected = self.to_act()
        if sorted(actions) != sorted(expected):
            raise IllegalAction(f"expected actions from seats {expected}, got {sorted(actions)}")
        for seat, action in actions.items():
            if not self.is_legal(seat, action):
                raise IllegalAction(f"seat {seat}: illegal action {action!r} in phase {self.phase}")
        phase = self.s["phase"]
        if phase == "action":
            return self._step_action(actions)
        if phase == "discussion":
            return self._step_discussion(actions)
        return self._step_vote(actions)

    def _remember(self, seat: int, text: str) -> None:
        self.s["memory"][seat].append(f"t{self.s['tick']}: {text}")

    def _end(self, winner: str | None, reason: str, events: list[dict[str, Any]]) -> None:
        self.s.update(phase="over", winner=winner, end_reason=reason, meeting=None)
        events.append({"kind": "game_end", "winner": winner, "reason": reason})

    def _check_elimination_win(self, events: list[dict[str, Any]]) -> bool:
        hidden, majority = len(self.living(HIDDEN)), len(self.living(MAJORITY))
        if hidden == 0:
            self._end(MAJORITY, "all_hidden_ejected", events)
        elif hidden >= majority:
            self._end(HIDDEN, "hidden_parity", events)
        return self.is_over

    def _step_action(self, actions: dict[int, Action]) -> list[dict[str, Any]]:
        s, cfg = self.s, self.config
        events: list[dict[str, Any]] = []
        order = sorted(actions)
        sab_was_active = s["sab"]["active"]
        killed: set[int] = set()

        def witnesses(room: str, exclude: set[int]) -> list[int]:
            return [p for p in self.living() if p not in exclude and s["location"][p] == room]

        # 1. kills
        for seat in order:
            act = actions[seat]
            if act["type"] != "kill" or act["target"] in killed:
                continue
            target, room = act["target"], s["location"][seat]
            killed.add(target)
            s["alive"][target] = False
            s["kill_cd"][seat] = cfg.kill_cooldown + 1  # decremented at the end of this tick
            s["bodies"].append({"seat": target, "room": room})
            events.append({"kind": "elimination", "cause": "kill", "seat": target,
                           "by": seat, "room": room})
            for p in witnesses(room, {seat}):
                self._remember(p, f"I saw {name(seat)} kill {name(target)} in {room}")
        live = [seat for seat in order if seat not in killed]
        # 2. sabotage repairs, tasks
        for seat in live:
            kind = actions[seat]["type"]
            room = s["location"][seat]
            if kind == "fix_sabotage" and s["sab"]["active"]:
                s["sab"]["fixes"] += 1
                for p in witnesses(room, {seat}):
                    self._remember(p, f"{name(seat)} worked on the sabotage in {room}")
                if s["sab"]["fixes"] >= cfg.sabotage_fix_required:
                    s["sab"] = {"active": False, "room": None, "ticks_left": 0, "fixes": 0}
                    s["sab_cd"] = cfg.sabotage_cooldown + 1
                    events.append({"kind": "sabotage_fixed", "by": seat, "room": room})
            elif kind in ("do_task", "fake_task"):
                if kind == "do_task":
                    task = next(t for t in s["tasks"][seat] if t["room"] == room and not t["done"])
                    task["done"] = True
                    events.append({"kind": "task_done", "seat": seat, "room": room})
                for p in witnesses(room, {seat}):
                    self._remember(p, f"{name(seat)} appeared to work on a task in {room}")
        # 3. new sabotage (first valid request wins)
        for seat in live:
            act = actions[seat]
            if act["type"] == "sabotage" and not s["sab"]["active"]:
                s["sab"] = {"active": True, "room": act["room"],
                            "ticks_left": cfg.sabotage_timer, "fixes": 0}
                events.append({"kind": "sabotage_started", "by": seat, "room": act["room"],
                               "ticks_left": cfg.sabotage_timer})
        # 4. meeting triggers (first in seat order wins)
        trigger = None
        for seat in live:
            act = actions[seat]
            if act["type"] == "report" and trigger is None:
                trigger = {"caller": seat, "reason": "body_report", "body": act["body"]}
            elif act["type"] == "call_meeting" and trigger is None:
                trigger = {"caller": seat, "reason": "emergency", "body": None}
        # 5. movement
        for seat in live:
            act = actions[seat]
            if act["type"] == "move":
                s["location"][seat] = act["room"]
        for seat in live:
            here = s["location"][seat]
            others = [name(p) for p in live if p != seat and s["location"][p] == here]
            bodies = [name(b["seat"]) for b in s["bodies"] if b["room"] == here]
            note = f"in {here} with {', '.join(others) if others else 'nobody'}"
            if bodies:
                note += f"; body of {', '.join(bodies)} here"
            self._remember(seat, note)
        # 6. win checks, timers
        if self._check_elimination_win(events):
            return events
        done, total = self.task_progress()
        if done >= total:
            self._end(MAJORITY, "tasks_complete", events)
            return events
        for seat in self.living(HIDDEN):
            s["kill_cd"][seat] = max(0, s["kill_cd"][seat] - 1)
        s["sab_cd"] = max(0, s["sab_cd"] - 1)
        if sab_was_active and s["sab"]["active"] and trigger is None:
            s["sab"]["ticks_left"] -= 1
            if s["sab"]["ticks_left"] <= 0:
                self._end(HIDDEN, "sabotage_timeout", events)
                return events
        s["tick"] += 1
        if trigger is not None:
            self._start_meeting(trigger, events)
        elif s["tick"] >= cfg.max_ticks:
            self._end(cfg.timeout_winner, "max_ticks", events)
        return events

    def _start_meeting(self, trigger: dict[str, Any], events: list[dict[str, Any]]) -> None:
        s = self.s
        caller = trigger["caller"]
        if trigger["reason"] == "emergency":
            s["meetings_left"][caller] -= 1
        for body in s["bodies"]:
            if body["seat"] not in s["public_dead"]:
                s["public_dead"].append(body["seat"])
        living = self.living()
        start = living.index(caller)
        s["meeting"] = {**trigger, "order": living[start:] + living[:start], "cursor": 0,
                        "transcript": []}
        s["meeting_count"] += 1
        s["phase"] = "discussion"
        events.append({"kind": "meeting_started", **trigger})

    def _step_discussion(self, actions: dict[int, Action]) -> list[dict[str, Any]]:
        meeting = self.s["meeting"]
        (seat, act), = actions.items()
        line: dict[str, Any] = {"seat": seat, "type": act["type"]}
        if act["type"] == "speak":
            line.update(intent=act["intent"], target=act["target"], message=act.get("message", ""))
        meeting["transcript"].append(line)
        meeting["cursor"] += 1
        if meeting["cursor"] >= self.config.discussion_rounds * len(meeting["order"]):
            self.s["phase"] = "vote"
        return [{"kind": "statement", **line}]

    def _step_vote(self, actions: dict[int, Action]) -> list[dict[str, Any]]:
        s = self.s
        events: list[dict[str, Any]] = []
        tally: dict[int | None, int] = {}
        votes: dict[str, int | None] = {}
        for seat in sorted(actions):
            target = actions[seat].get("target") if actions[seat]["type"] == "vote" else None
            votes[str(seat)] = target
            tally[target] = tally.get(target, 0) + 1
        top = max(tally.values())
        leaders = [target for target, count in tally.items() if count == top]
        ejected = leaders[0] if len(leaders) == 1 and leaders[0] is not None else None
        events.append({"kind": "vote_result", "votes": votes, "ejected": ejected})
        summary = ", ".join(f"{name(int(v))}->{'skip' if t is None else name(t)}"
                            for v, t in votes.items())
        for seat in self.living():
            self._remember(seat, f"meeting vote: {summary}; ejected: "
                                 f"{'nobody' if ejected is None else name(ejected)}")
        if ejected is not None:
            s["alive"][ejected] = False
            s["public_dead"].append(ejected)
            events.append({"kind": "elimination", "cause": "vote", "seat": ejected})
        if self._check_elimination_win(events):
            return events
        done, total = self.task_progress()
        if done >= total:
            self._end(MAJORITY, "tasks_complete", events)
            return events
        for seat in self.living():
            s["location"][seat] = "hub"
        for seat in self.living(HIDDEN):
            s["kill_cd"][seat] = self.config.kill_cooldown
        s["bodies"] = []
        s["meeting"] = None
        s["phase"] = "action"
        if s["tick"] >= self.config.max_ticks:
            self._end(self.config.timeout_winner, "max_ticks", events)
        return events
