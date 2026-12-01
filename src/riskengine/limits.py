"""Risk limits and alerts."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Limit:
    name: str
    metric: str          # key in the metrics dict
    hard: float          # breach threshold (metric must be <= hard)
    soft: float | None = None   # warning threshold (default 80% of hard)

    def evaluate(self, value: float) -> dict:
        soft = self.soft if self.soft is not None else 0.8 * self.hard
        if value > self.hard: status = "BREACH"
        elif value > soft: status = "WARNING"
        else: status = "OK"
        return {"limit": self.name, "metric": self.metric, "value": float(value), "soft": soft,
                "hard": self.hard, "utilisation": float(value / self.hard) if self.hard else float("inf"),
                "status": status}


@dataclass
class LimitSet:
    limits: list

    def check(self, metrics: dict) -> list:
        out = []
        for l in self.limits:
            if l.metric not in metrics:
                raise KeyError(f"metric '{l.metric}' not provided for limit '{l.name}'")
            out.append(l.evaluate(metrics[l.metric]))
        return out


def position_metrics(portfolio) -> dict:
    w = np.abs(portfolio.values) / portfolio.gross
    return {"max_position_pct_gross": float(w.max()), "gross_to_nav": portfolio.gross / portfolio.nav,
            "hhi": float((w ** 2).sum()), "n_positions": len(w)}


def check_limits(limit_set: LimitSet, metrics: dict) -> dict:
    res = limit_set.check(metrics)
    return {"results": res, "breaches": [r for r in res if r["status"] == "BREACH"],
            "warnings": [r for r in res if r["status"] == "WARNING"],
            "ok": all(r["status"] != "BREACH" for r in res)}


def format_alerts(report: dict) -> list:
    msgs = []
    for r in report["breaches"]:
        msgs.append(f"[BREACH] {r['limit']}: {r['value']:.4g} > hard limit {r['hard']:.4g} ({r['utilisation']:.0%})")
    for r in report["warnings"]:
        msgs.append(f"[WARN] {r['limit']}: {r['value']:.4g} above soft limit {r['soft']:.4g} ({r['utilisation']:.0%})")
    return msgs
