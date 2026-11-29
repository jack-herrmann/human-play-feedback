import pytest

from conftest import archived_lineage, outcome_dict
from humanplay.io import read_jsonl, write_jsonl
from humanplay.paths import Zone, ZoneError, zone_of
from humanplay.schemas import GameOutcome


def fresh(game_id="g1"):
    return GameOutcome.model_validate(outcome_dict(game_id))


def archived(game_id="a1"):
    return GameOutcome.model_validate(outcome_dict(game_id, lineage=archived_lineage()))


def test_zone_lookup(tmp_path):
    assert zone_of(tmp_path / "data/fresh/r/x.jsonl", tmp_path) is Zone.FRESH
    assert zone_of(tmp_path / "traces/fresh/r/x.json", tmp_path) is Zone.FRESH
    assert zone_of(tmp_path / "data/derived/archived/x.json", tmp_path) is Zone.ARCHIVED
    assert zone_of(tmp_path / "data/archive/x.jsonl", tmp_path) is Zone.ARCHIVE_MIRROR
    assert zone_of(tmp_path / "docs/x.jsonl", tmp_path) is None


def test_round_trip_in_fresh_zone(tmp_path):
    path = write_jsonl(tmp_path / "data/fresh/r1/outcomes.jsonl", [fresh("g1"), fresh("g2")], root=tmp_path)
    assert [o.game_id for o in read_jsonl(path, GameOutcome)] == ["g1", "g2"]
    with pytest.raises(FileExistsError):
        write_jsonl(path, [fresh("g3")], root=tmp_path)


@pytest.mark.parametrize(
    "relative, records",
    [
        ("data/fresh/r1/o.jsonl", "archived"),
        ("data/derived/archived/o.jsonl", "fresh"),
        ("data/archive/o.jsonl", "archived"),
        ("traces/archive/o.jsonl", "fresh"),
        ("docs/o.jsonl", "fresh"),
        ("data/derived/fresh/o.jsonl", "mixed"),
    ],
)
def test_writes_that_would_mix_zones_are_refused(tmp_path, relative, records):
    batch = {"fresh": [fresh()], "archived": [archived()], "mixed": [fresh(), archived()]}[records]
    with pytest.raises(ZoneError):
        write_jsonl(tmp_path / relative, batch, root=tmp_path)
    assert not (tmp_path / relative).exists()
