"""TrueSkill Through Time rankings.

Every debate from last season and this season goes into one history. Each
tournament is a time step, a debater's skill can drift between tournaments,
and the whole history is smoothed forwards and backwards, so later results
also revise earlier estimates. In partner events, skill belongs mostly to the
two debaters, so it follows them to new partners. Last season is the starting
point for this season: a returning debater begins where they finished, with the
uncertainty widened by the time that has passed.
"""

import json
import math
import os
from datetime import date

import pandas as pd
import trueskillthroughtime as ttt

from debaters import identify_debaters, merge_counters
from load_config import load_config
from main import RankingSystem

# Model scale: one unit of skill is one unit of round-to-round performance
# noise (beta).
BETA = 1.0
# Prior for a debater seen for the first time.
PRIOR_MU = 0.0
PRIOR_SIGMA = 1.5
# Share of a partnership's prior variance that belongs to its two debaters and
# follows them to other partners. The rest belongs to the partnership itself.
# Backtested on PF, HS policy and college policy (7247 held-out rounds): 0.75
# cut log loss by 0.011 against rating partnerships alone (a share of 0), and by
# 0.03 to 0.06 for debaters with a new partner. 1.0 did as well overall, but 0.75
# keeps more uncertainty on pairs that have hardly debated together.
DEBATER_SHARE = 0.75
# How far below last season's debaters a debater first seen this season starts.
# With last season included, 1.2 (about 250 rating points) beat 0, 0.4 and 0.8 in
# LD, PF and college policy backtests; 1.2 was the largest value tried. It covers
# both returners improving over the summer and newcomers being less experienced.
HEAD_START = 1.2
# Skill drift per day. Variance grows by GAMMA**2 per day between tournaments.
# 0.06 is about 12.5 rating points per day, 33 per week.
# Tuned with src/evaluate_models.py on all four formats (last four
# tournaments of each held out, 5968 rounds pooled): log loss 0.5983 at 0.03,
# 0.5981 at 0.0454, 0.5980 at 0.06, 0.5980 at 0.075, all within noise of each
# other; 0.12 was worse in every format. 0.06 sits mid-plateau and lets recent
# form count more than slower settings do.
GAMMA = 0.06
# Days assumed between an undated archived season's last tournament and this
# season's first. Seasons with dates use the real gap instead.
OFFSEASON_DAYS = 100
# Archived configs list tournaments in order without dates; space them a week apart.
ARCHIVE_SPACING_DAYS = 7
# Marks last season's tournaments in the comparisons.
PREVIOUS_PREFIX = "previous:"
# Hidden player on the aff team of every debate. Its skill is the aff side advantage.
AFF_PLAYER = "__AFF_SIDE__"
# Convert a skill difference on this model's probit scale to the logit scale
# RankingSystem reports on: P(win) = Phi(d / (sqrt(2) * beta)) ~ logistic(1.702 * d / (sqrt(2) * beta)).
LOGIT_PER_SKILL = 1.702 / (math.sqrt(2) * BETA)


def tournament_dates(config_path: str) -> dict:
    """Maps tournament slug -> date ordinal, or None for configs without dates."""
    with open(config_path) as config_file:
        tournaments = json.load(config_file).get("tournaments", {})
    if isinstance(tournaments, dict):
        return {slug: date.fromisoformat(day).toordinal() for slug, day in tournaments.items()}
    return None


def tournament_days(config_path: str) -> dict:
    """Maps tournament slug -> day number within its season (first tournament = 0).

    Configs with dates map slug -> ISO date. Archived configs that are a plain
    list in order get their tournaments spaced ARCHIVE_SPACING_DAYS apart.
    """
    dates = tournament_dates(config_path)
    if dates is not None:
        first = min(dates.values())
        return {slug: day - first for slug, day in dates.items()}
    with open(config_path) as config_file:
        tournaments = json.load(config_file).get("tournaments", [])
    return {slug: i * ARCHIVE_SPACING_DAYS for i, slug in enumerate(tournaments)}


class TTTRankingSystem(RankingSystem):
    """Rankings from TrueSkill Through Time, seeded with last season's results"""

    UNCERTAINTY_PENALTY = 1

    def __init__(
        self,
        config_path: str,
        format_dir: str = "",
        tournaments_root: str = "./tournaments",
        previous_season: tuple | None = None,
        gamma: float = GAMMA,
        prior_sigma: float = PRIOR_SIGMA,
        debater_share: float = DEBATER_SHARE,
    ):
        """
        Args:
            previous_season: optional (config_path, tournaments_root) for last
                season. Its games are added to the history before this season's.
            gamma: skill drift per day
            prior_sigma: uncertainty of an entry seen for the first time
            debater_share: see DEBATER_SHARE
        """
        super().__init__(config_path, format_dir, tournaments_root)
        self.config_path = config_path
        self.previous_season = previous_season
        self.gamma = gamma
        self.prior_sigma = prior_sigma
        self.debater_share = debater_share
        self.previous = None
        self.returning = set()
        self.history = None
        self._day = 0

    def update_from_tournament(self, tournament: str) -> None:
        start = len(self.comparisons)
        super().update_from_tournament(tournament)
        for comparison in self.comparisons[start:]:
            comparison["day"] = self._day
            comparison["tournament"] = tournament

    def _load_previous_season(self) -> list:
        """Returns last season's comparisons, with days ending before this season starts."""
        if self.previous_season is None:
            return []
        config_path, tournaments_root = self.previous_season
        previous = RankingSystem(config_path, self.format_dir, tournaments_root)
        previous.strict_entries = False
        # Match identities across seasons with this season's multi-team list.
        previous.config["multi_team_debaters"] = sorted(
            set(previous.config.get("multi_team_debaters", []))
            | set(self.config.get("multi_team_debaters", []))
        )
        previous.config["merged_entries"] = self.config.get("merged_entries", [])
        days = tournament_days(config_path)
        previous_dates = tournament_dates(config_path)
        current_dates = tournament_dates(self.config_path)
        if previous_dates and current_dates:
            # Both seasons have dates: place last season on the real calendar.
            offset = min(previous_dates.values()) - min(current_dates.values())
        else:
            offset = -(max(days.values()) + OFFSEASON_DAYS) if days else 0
        comparisons = []
        for tournament in previous.config["tournaments"]:
            start = len(previous.comparisons)
            previous.update_from_tournament(tournament)
            for comparison in previous.comparisons[start:]:
                comparison["day"] = days[tournament] + offset
                comparison["tournament"] = f"{PREVIOUS_PREFIX}{tournament}"
            comparisons.extend(previous.comparisons[start:])
        self.previous = previous
        return comparisons

    def lineups(self) -> dict:
        """Maps each entry's hash to the players whose skills add up to its skill.

        An LD entry is one player. A partnership is its two debaters, plus a
        player for the partnership itself when DEBATER_SHARE is below 1.
        """
        systems = [s for s in (self.previous, self) if s is not None]
        entries = {
            row["hash"]: (row["Institution"], row["Entry"])
            for system in systems
            for _, row in system.debaters.iterrows()
        }
        if self.format_dir == "hsld" or self.debater_share == 0:
            return {entry: [entry] for entry in entries}
        attendance = {
            (i, tournament): hashes
            for i, system in enumerate(systems)
            for tournament, hashes in system.attendance.items()
        }
        speakers = merge_counters(*(system.speakers for system in systems))
        debaters = identify_debaters(
            entries,
            speakers,
            attendance,
            self.config.get("debater_transfers", []),
            self.config.get("debater_namesakes", []),
        )
        pair = self.debater_share < 1
        return {entry: ids + [entry] * pair for entry, ids in debaters.items()}

    def _variance_share(self, entry: str, player: str) -> float:
        """Share of an entry's prior variance and drift that one of its players has."""
        if len(self.lineup[entry]) == 1:
            return 1.0
        return 1 - self.debater_share if player == entry else self.debater_share / 2

    def _starting_mu(self, entry: str, player: str) -> float:
        """Mean skill of a player with no earlier results."""
        size = len(self.lineup[entry])
        mu = PRIOR_MU * self._variance_share(entry, player)
        is_pairing = size > 1 and player == entry
        if not self.returning or player in self.returning or is_pairing:
            return mu
        return mu - HEAD_START / min(size, 2)

    def entry_skill(self, latest: dict, entry: str, day: int) -> tuple[float, float]:
        """An entry's (mean, variance) on a day, summed over its players.

        latest maps each player to their last (day, posterior). Players without
        one sit at the prior, and the rest gain drift since they last competed.
        """
        mu = variance = 0.0
        for player in self.lineup[entry]:
            share = self._variance_share(entry, player)
            if player in latest:
                last_day, posterior = latest[player]
                mu += posterior.mu
                variance += posterior.sigma**2 + max(day - last_day, 0) * share * self.gamma**2
            else:
                mu += self._starting_mu(entry, player)
                variance += share * self.prior_sigma**2
        return mu, variance

    def run(self, output_prefix: str = "", tournaments: list = None) -> None:
        if tournaments is None:
            tournaments = self.config.get("tournaments", [])
        days = tournament_days(self.config_path)
        for tournament in tournaments:
            print(f"\nProcessing tournament: {tournament}")
            self._day = days[tournament]
            self.update_from_tournament(tournament)
        self.generate_rankings(output_prefix)

    def fit_history(self, comparisons: list):
        """Fits TrueSkill Through Time to comparisons (dicts with aff, neg, day, ballots)."""
        # Players with rounds last season. Empty when only this season is fitted.
        self.returning = {
            player
            for comparison in comparisons
            if comparison["tournament"].startswith(PREVIOUS_PREFIX)
            for side in ("aff", "neg")
            for player in self.lineup[comparison[side]]
        }
        composition, results, times = [], [], []
        for comparison in comparisons:
            # A panel counts as a win for the side that took the decision.
            # TTT has no per-game weights, so split panels count as full wins.
            aff_won = comparison["aff_ballots"] > comparison["neg_ballots"]
            aff, neg = (self.lineup[comparison[side]] for side in ("aff", "neg"))
            composition.append([[*aff, AFF_PLAYER], neg])
            results.append([1, 0] if aff_won else [0, 1])
            times.append(comparison["day"])
        priors = {
            # The side advantage is a constant: no performance noise, no drift.
            AFF_PLAYER: ttt.Player(ttt.Gaussian(0.0, 1.0), beta=0.0, gamma=0.0),
        }
        for comparison in comparisons:
            for entry in (comparison["aff"], comparison["neg"]):
                players = self.lineup[entry]
                for player in players:
                    if player in priors:
                        continue
                    share = self._variance_share(entry, player)
                    # Round-to-round noise comes from the debaters, not the pairing.
                    noise = 0 if len(players) > 1 and player == entry else 1 / min(len(players), 2)
                    priors[player] = ttt.Player(
                        ttt.Gaussian(
                            self._starting_mu(entry, player),
                            math.sqrt(share) * self.prior_sigma,
                        ),
                        beta=math.sqrt(noise) * BETA,
                        gamma=math.sqrt(share) * self.gamma,
                    )
        history = ttt.History(
            composition,
            results,
            times,
            priors=priors,
            mu=PRIOR_MU,
            sigma=self.prior_sigma,
            beta=BETA,
            gamma=self.gamma,
        )
        history.convergence(verbose=False)
        return history

    def _fit_skills(self) -> pd.DataFrame:
        comparisons = self._load_previous_season() + self.comparisons
        self.lineup = self.lineups()
        if not comparisons:
            return pd.DataFrame(columns=["ability", "se"])
        self.history = self.fit_history(comparisons)
        curves = self.history.learning_curves()
        aff = curves[AFF_PLAYER][-1][1]
        self.aff_advantage = LOGIT_PER_SKILL * aff.mu

        # Report each debater as of the last tournament in this season, so
        # someone who hasn't competed lately carries the extra drift uncertainty.
        season_end = max(c["day"] for c in self.comparisons) if self.comparisons else 0
        latest = {player: curve[-1] for player, curve in curves.items()}
        # Newcomers start at RATING_BASE whether or not last season is included.
        offset = HEAD_START if self.returning else 0.0
        rows = {}
        for entry in {c[side] for c in comparisons for side in ("aff", "neg")}:
            mu, variance = self.entry_skill(latest, entry, season_end)
            rows[entry] = {
                "ability": LOGIT_PER_SKILL * (mu + offset),
                "se": LOGIT_PER_SKILL * math.sqrt(variance),
            }
        self.skills = pd.DataFrame.from_dict(rows, orient="index")
        return self.skills


def previous_season_for(format_dir: str, season: str = "2025-26"):
    """(config_path, tournaments_root) for an archived season, if it exists."""
    config_path = f"archive/{season}/config/{format_dir}-config.json"
    tournaments_root = f"archive/{season}/tournaments"
    if os.path.exists(config_path) and os.path.isdir(f"{tournaments_root}/{format_dir}"):
        return config_path, tournaments_root
    return None
