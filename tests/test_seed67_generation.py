import pytest

from infinite_chart.seed67_generation import conditions, save


def test_generation_conditions_preserve_fixed_budget():
    rows = conditions()
    assert len(rows) == 12
    assert sum(n for _, n in rows) == 1088
    assert {c.seed for c, _ in rows[:9]} == {67, 114514, 1919810}
    assert {(c.seed, c.difficulty) for c, _ in rows[:9]} == {
        (s, d) for s in (67, 114514, 1919810) for d in (1, 5, 10)}
    assert all(c.bars_per_section == 8 for c, _ in rows)
    assert [(c.bpm, c.difficulty, n) for c, n in rows[9:]] == [
        (80, 5, 64), (200, 10, 64), (150, 10, 384)]


def test_records_cannot_be_overwritten(tmp_path):
    path = tmp_path / "record.json"
    save(path, {"seed": 67})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save(path, {"seed": 20261211})
    assert path.read_bytes() == before
