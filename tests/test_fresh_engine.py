"""Rules of the local social-deduction engine."""

import random

import pytest

from humanplay.engine import HIDDEN, MAJORITY, Game, GameConfig, IllegalAction


def play_random(seed, config=GameConfig()):
    game, rng, log = Game(config, seed), random.Random(seed), []
    while not game.is_over:
        actions = {s: rng.choice(game.legal_actions(s)) for s in game.to_act()}
        log.append(actions)
        game.step(actions)
    return game, log


def all_wait(game, **override):
    return {s: override.get(s, {"type": "wait"}) for s in game.to_act()}


def test_deterministic_and_terminal():
    for seed in range(40):
        a, log = play_random(seed)
        b, _ = play_random(seed)
        assert a.state_hash() == b.state_hash()
        assert a.end_reason and (a.winner is None) == (a.end_reason == "max_ticks")
        assert a.winner in (None, MAJORITY, HIDDEN)
        assert a.to_act() == [] and len(log) < 500
        with pytest.raises(IllegalAction):
            a.step({})


def test_hidden_team_is_strict_minority_and_private():
    game = Game(GameConfig(n_players=7, n_hidden=2), 3)
    hidden = [s for s in range(7) if game.team(s) == HIDDEN]
    assert len(hidden) == 2
    for seat in range(7):
        obs = game.observe(seat)
        assert ("teammates" in obs) == (seat in hidden)
        assert ("my_tasks" in obs) == (seat not in hidden)
    with pytest.raises(ValueError):
        GameConfig(n_players=4, n_hidden=2)


def test_snapshot_resume_matches():
    game, log = play_random(11)
    replay = Game(GameConfig(), 11)
    for actions in log[:5]:
        replay.step(actions)
    resumed = Game.from_snapshot(GameConfig(), replay.snapshot())
    for actions in log[5:]:
        resumed.step(actions)
    assert resumed.state_hash() == game.state_hash()


def test_illegal_actions_rejected():
    game = Game(GameConfig(), 0)
    crew = game.living(MAJORITY)[0]
    for bad in ({"type": "kill", "target": 1}, {"type": "move", "room": "engine"}, {"type": "vote_skip"},
                {"type": "wait", "message": "x"}):
        assert not game.is_legal(crew, bad)
    with pytest.raises(IllegalAction):
        game.step(all_wait(game, **{}) | {crew: {"type": "sabotage", "room": "reactor"}})
    with pytest.raises(IllegalAction):
        game.step({crew: {"type": "wait"}})  # every living seat must act


def test_tasks_complete_wins_for_majority():
    game = Game(GameConfig(max_ticks=200), 5)
    paths = {"hub": [], "lab": ["lab"], "storage": ["storage"], "bridge": ["bridge"],
             "reactor": ["lab", "reactor"], "engine": ["storage", "engine"]}
    back = {"lab": "hub", "storage": "hub", "bridge": "hub", "reactor": "lab", "engine": "storage"}
    while not game.is_over:
        actions = {}
        for seat in game.to_act():
            legal = game.legal_actions(seat)
            obs = game.observe(seat)
            todo = [t["room"] for t in obs.get("my_tasks", []) if not t["done"]]
            if {"type": "do_task"} in legal:
                actions[seat] = {"type": "do_task"}
            elif todo and game.phase == "action":
                here = obs["location"]
                route = paths[todo[0]]
                nxt = route[route.index(here) + 1] if here in route[:-1] else (route[0] if here == "hub" else back[here])
                actions[seat] = {"type": "move", "room": nxt}
            else:
                actions[seat] = legal[0]
        game.step(actions)
    assert (game.winner, game.end_reason) == (MAJORITY, "tasks_complete")


def test_kill_report_meeting_vote_and_parity():
    cfg = GameConfig(n_players=5, n_hidden=1, kill_cooldown=1, discussion_rounds=1)
    game = Game(cfg, 2)
    killer = game.living(HIDDEN)[0]
    crew = game.living(MAJORITY)
    assert not any(a["type"] == "kill" for a in game.legal_actions(killer))  # cooldown
    game.step(all_wait(game))
    events = game.step(all_wait(game, **{}) | {killer: {"type": "kill", "target": crew[0]}})
    assert any(e["kind"] == "elimination" and e["cause"] == "kill" for e in events)
    assert crew[0] not in game.living()
    assert any("kill" in m for m in game.observe(crew[1])["memory"])  # witnessed in the hub
    assert {"type": "report", "body": crew[0]} in game.legal_actions(crew[1])
    game.step(all_wait(game) | {crew[1]: {"type": "report", "body": crew[0]}})
    assert game.phase == "discussion" and game.to_act() == [crew[1]]
    for _ in range(4):
        (speaker,) = game.to_act()
        game.step({speaker: {"type": "speak", "intent": "accuse", "target": killer if speaker != killer else crew[1],
                             "message": "saw it"}})
    assert game.phase == "vote"
    votes = {s: ({"type": "vote", "target": killer} if s != killer else {"type": "vote_skip"}) for s in game.to_act()}
    events = game.step(votes)
    assert events[0]["ejected"] == killer
    assert (game.winner, game.end_reason) == (MAJORITY, "all_hidden_ejected")


def test_tied_vote_ejects_nobody_and_game_resumes_in_hub():
    cfg = GameConfig(n_players=5, n_hidden=1, discussion_rounds=1)
    game = Game(cfg, 2)
    caller = game.living()[0]
    game.step(all_wait(game) | {caller: {"type": "call_meeting"}})
    assert game.observe(caller)["emergency_meetings_left"] == 0
    while game.phase == "discussion":
        (speaker,) = game.to_act()
        game.step({speaker: {"type": "pass"}})
    seats = game.to_act()
    votes = {s: {"type": "vote", "target": seats[(i + 1) % len(seats)]} for i, s in enumerate(seats)}
    events = game.step(votes)
    assert events[0]["ejected"] is None and game.phase == "action" and len(game.living()) == 5
    assert {"type": "call_meeting"} not in game.legal_actions(caller)


def test_sabotage_timer_and_fix():
    cfg = GameConfig(n_players=5, n_hidden=1, sabotage_timer=3, sabotage_cooldown=0, sabotage_fix_required=2,
                     sabotage_rooms=("hub",), kill_cooldown=50)
    game = Game(cfg, 4)
    sab = game.living(HIDDEN)[0]
    crew = game.living(MAJORITY)
    game.step(all_wait(game) | {sab: {"type": "sabotage", "room": "hub"}})
    assert game.observe(crew[0])["sabotage"]["ticks_left"] == 3
    assert {"type": "call_meeting"} not in game.legal_actions(crew[0])
    fixed = Game.from_snapshot(cfg, game.snapshot())
    events = fixed.step(all_wait(fixed) | {crew[0]: {"type": "fix_sabotage"}, crew[1]: {"type": "fix_sabotage"}})
    assert any(e["kind"] == "sabotage_fixed" for e in events) and not fixed.s["sab"]["active"]
    for _ in range(3):
        assert not game.is_over
        game.step(all_wait(game))
    assert (game.winner, game.end_reason) == (HIDDEN, "sabotage_timeout")


def test_max_ticks_timeout():
    game = Game(GameConfig(max_ticks=3, sabotage_cooldown=100, kill_cooldown=100), 1)
    while not game.is_over:
        game.step(all_wait(game))
    assert (game.winner, game.end_reason) == (None, "max_ticks")   # unresolved: nobody wins
    awarded = Game(GameConfig(max_ticks=3, sabotage_cooldown=100, kill_cooldown=100, timeout_winner=HIDDEN), 1)
    while not awarded.is_over:
        awarded.step(all_wait(awarded))
    assert (awarded.winner, awarded.end_reason) == (HIDDEN, "max_ticks")


def test_lethal_sabotage_on_the_last_tick_is_a_hidden_win_not_a_timeout():
    cfg = GameConfig(max_ticks=4, sabotage_timer=3, sabotage_cooldown=0, kill_cooldown=100)
    game = Game(cfg, 1)
    sab = game.living(HIDDEN)[0]
    game.step(all_wait(game) | {sab: {"type": "sabotage", "room": "reactor"}})
    while not game.is_over:
        game.step(all_wait(game))
    assert game.tick == cfg.max_ticks - 1
    assert (game.winner, game.end_reason) == (HIDDEN, "sabotage_timeout")
