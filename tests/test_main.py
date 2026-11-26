import runpy
import sys


def test_module_main_invokes_cli(monkeypatch, capsys):
    called = False

    def fake_main():
        nonlocal called
        called = True

    monkeypatch.setattr("decider.cli.main", fake_main)
    monkeypatch.setattr(sys, "argv", ["decider", "--version"])
    runpy.run_module("decider.__main__", run_name="__main__")
    assert called is True
