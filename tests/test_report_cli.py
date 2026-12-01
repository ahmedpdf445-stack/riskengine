import pytest
from riskengine import *
from riskengine.cli import main

def test_report_contains_sections(pf, capsys):
    ls = LimitSet([Limit("pos", "max_position_pct_gross", 0.2), Limit("var", "var_pct_nav", 0.5)])
    t = build_report(pf, ls)
    for s in ["VaR / ES", "Risk contributions", "Stress scenarios", "Limits", "Caveats", "historical", "evt-gpd"]:
        assert s in t
    assert "[BREACH] pos" in t

def test_report_deterministic(pf): assert build_report(pf, seed=5) == build_report(pf, seed=5)

def test_cli_synthetic(capsys):
    assert main(["report", "--synthetic"]) == 0
    assert "Risk report" in capsys.readouterr().out

def test_cli_length_mismatch():
    with pytest.raises(SystemExit): main(["report", "--tickers", "A,B", "--values", "1"])
