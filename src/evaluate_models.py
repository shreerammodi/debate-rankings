"""Backtest: fit each model on everything before a tournament, predict that tournament.

Usage: python src/evaluate_models.py [format_dir] [first held-out tournament] [gamma,sigma[,share] ...]
Prints log loss, Brier score and accuracy on the held-out rounds (panels count
as one round, scored by who won the decision).
"""

import json
import math
import os
import sys

import pandas as pd

from main import RankingSystem
from ttt_ranking import (
    AFF_PLAYER,
    BETA,
    DEBATER_SHARE,
    TTTRankingSystem,
    previous_season_for,
    tournament_days,
)


def load_season(format_dir: str):
    """Returns (system, comparisons tagged with day and tournament, ordered tournaments)."""
    config_path = f"config/{format_dir}-config.json"
    system = TTTRankingSystem(config_path, format_dir)
    days = tournament_days(config_path)
    for tournament in system.config["tournaments"]:
        system._day = days[tournament]
        system.update_from_tournament(tournament)
    return system, system.comparisons, system.config["tournaments"]


def score(predictions: list) -> dict:
    """predictions: list of (p_aff, aff_won)"""
    eps = 1e-6
    log_loss = -sum(
        math.log(max(p if won else 1 - p, eps)) for p, won in predictions
    ) / len(predictions)
    brier = sum((p - won) ** 2 for p, won in predictions) / len(predictions)
    accuracy = sum((p > 0.5) == won for p, won in predictions) / len(predictions)
    return {"rounds": len(predictions), "log_loss": log_loss, "brier": brier, "accuracy": accuracy}


def predict_bradley_terry(train: list, test: list) -> list:
    system = RankingSystem.__new__(RankingSystem)
    system.comparisons = train
    skills = system._fit_skills()
    out = []
    for c in test:
        a = skills["ability"].get(c["aff"], 0.0)
        n = skills["ability"].get(c["neg"], 0.0)
        p = 1 / (1 + math.exp(-(a - n + system.aff_advantage)))
        out.append((p, c["aff_ballots"] > c["neg_ballots"]))
    return out


def predict_ttt(
    system: TTTRankingSystem,
    train: list,
    test: list,
    gamma: float,
    prior_sigma: float,
    debater_share: float = DEBATER_SHARE,
) -> list:
    """system supplies the entries, so load its tournaments (and last season) first."""
    system.gamma, system.prior_sigma, system.debater_share = gamma, prior_sigma, debater_share
    system.lineup = system.lineups()
    history = system.fit_history(train)
    latest = {player: curve[-1] for player, curve in history.learning_curves().items()}
    aff_side = latest[AFF_PLAYER][1]

    out = []
    for c in test:
        mu_a, var_a = system.entry_skill(latest, c["aff"], c["day"])
        mu_n, var_n = system.entry_skill(latest, c["neg"], c["day"])
        sd = math.sqrt(2 * BETA**2 + var_a + var_n + aff_side.sigma**2)
        z = (mu_a + aff_side.mu - mu_n) / sd
        p = 0.5 * (1 + math.erf(z / math.sqrt(2)))
        out.append((p, c["aff_ballots"] > c["neg_ballots"]))
    return out


def main():
    format_dir = sys.argv[1] if len(sys.argv) > 1 else "hsld"
    first_holdout = sys.argv[2] if len(sys.argv) > 2 else None
    grid = [(g, s) for g in (0.005, 0.01, 0.02, 0.04) for s in (1.0, 1.5, 2.5)]
    if len(sys.argv) > 3:
        grid = [tuple(float(x) for x in pair.split(",")) for pair in sys.argv[3:]]

    system, comparisons, order = load_season(format_dir)
    previous = []
    if previous_season_for(format_dir):
        system.previous_season = previous_season_for(format_dir)
        previous = system._load_previous_season()

    holdouts = order[order.index(first_holdout):] if first_holdout else order[-4:]
    if os.environ.get("EVAL_ONLY"):
        holdouts = holdouts[:1]
    results = {}
    for tournament in holdouts:
        cutoff = min(c["day"] for c in comparisons if c["tournament"] == tournament)
        train = [c for c in comparisons if c["day"] < cutoff]
        test = [c for c in comparisons if c["tournament"] == tournament]
        if not test:
            continue
        print(f"Held out {tournament}: {len(test)} rounds", flush=True)
        runs = {
            "BT": lambda: predict_bradley_terry(train, test),
        }
        for gamma, sigma, *share in grid:
            name = f"TTT g={gamma} s={sigma}" + "".join(f" share={x}" for x in share)
            runs[name] = lambda p=(gamma, sigma, *share): predict_ttt(
                system, previous + train, test, *p
            )
            runs[f"{name}, no last season"] = lambda p=(gamma, sigma, *share): predict_ttt(
                system, train, test, *p
            )
        for name, run in runs.items():
            results.setdefault(name, []).extend(run())

    if os.environ.get("EVAL_SAVE"):
        # Save raw predictions so separate runs can be pooled.
        with open(os.environ["EVAL_SAVE"], "w") as out:
            json.dump(results, out)
    table = pd.DataFrame({name: score(p) for name, p in results.items()}).T
    print(table.sort_values("log_loss").round(4).to_string())


if __name__ == "__main__":
    main()
