from app import render_table


def test_render_table() -> None:
    out = render_table([["alice", "10"]], ["user", "score"])
    assert "alice" in out and "10" in out and "+" in out