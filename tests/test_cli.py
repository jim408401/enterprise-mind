from enterprise_mind import cli, launcher


def test_no_subcommand_runs_start(monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "start", lambda *a, **k: calls.append((a, k)) or 0)
    assert cli.main([]) == 0
    assert cli.main(["--pull", "--no-browser"]) == 0
    assert calls[1][1] == {"auto_pull": True, "open_browser": False}
