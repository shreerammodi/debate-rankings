import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ttt_ranking import AFF_PLAYER, TTTRankingSystem


def write_tournament(root: Path, name: str, rounds: list) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    pd.DataFrame(
        [
            {"Institution": "Alpha", "Entry": "Alice", "Code": "Alpha A"},
            {"Institution": "Beta", "Entry": "Bob", "Code": "Beta B"},
            {"Institution": "Gamma", "Entry": "Cara", "Code": "Gamma C"},
        ]
    ).to_csv(folder / "entries.csv", index=False)
    for i, (aff, neg, win) in enumerate(rounds):
        pd.DataFrame(
            [{"Aff": aff, "Neg": neg, "Judge": "J", "Win": win}]
        ).to_csv(folder / f"0{i}-round.csv", index=False)


class TTTRankingTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cwd = os.getcwd()
        os.chdir(self.root)
        (self.root / "output").mkdir()

    def tearDown(self):
        os.chdir(self.cwd)
        self.directory.cleanup()

    def test_ranks_winner_first_and_hides_side_player(self):
        season = self.root / "tournaments" / "fmt"
        write_tournament(season, "one", [("Alpha A", "Beta B", "Aff"), ("Beta B", "Alpha A", "Neg")])
        write_tournament(season, "two", [("Alpha A", "Gamma C", "Aff"), ("Gamma C", "Beta B", "Neg")])
        (self.root / "config.json").write_text(
            json.dumps({"tournaments": {"one": "2026-09-01", "two": "2026-09-08"}})
        )

        system = TTTRankingSystem("config.json", "fmt")
        system.run("t_")

        rankings = pd.read_csv("output/t_full_rankings.csv")
        self.assertEqual(rankings.iloc[0]["Name"], "Alice")
        self.assertEqual(len(rankings), 3)
        self.assertNotIn(AFF_PLAYER, set(rankings["Hash"]))

    def test_merge_covers_only_the_schools_it_lists(self):
        season = self.root / "tournaments" / "hsld"
        schools = {"one": ("Alpha", "Beta"), "two": ("Alpha Independent", "Beta"), "three": ("Gamma", "Beta")}
        for tournament, (first, second) in schools.items():
            folder = season / tournament
            folder.mkdir(parents=True)
            pd.DataFrame(
                [
                    {"Institution": first, "Entry": "Alice Li", "Code": "A"},
                    {"Institution": second, "Entry": "Bob Wu", "Code": "B"},
                ]
            ).to_csv(folder / "entries.csv", index=False)
            pd.DataFrame([{"Aff": "A", "Neg": "B", "Judge": "J", "Win": "Aff"}]).to_csv(
                folder / "00-round.csv", index=False
            )
        (self.root / "config.json").write_text(
            json.dumps(
                {
                    "merged_entries": [
                        {"names": ["Alice Li"], "schools": ["Alpha", "Alpha Independent"]}
                    ],
                    "tournaments": {"one": "2026-09-01", "two": "2026-09-08", "three": "2026-09-15"},
                }
            )
        )

        TTTRankingSystem("config.json", "hsld").run("t_")

        rankings = pd.read_csv("output/t_full_rankings.csv")
        alices = rankings[rankings["Name"] == "Alice Li"].set_index("School")["Matches"]
        self.assertEqual(alices.to_dict(), {"Alpha": 2, "Gamma": 1})

    def write_partner_tournament(self, name: str, entries: list, rounds: list) -> None:
        folder = self.root / "tournaments" / "hspf" / name
        folder.mkdir(parents=True)
        pd.DataFrame(entries, columns=["Institution", "Entry", "Code"]).to_csv(
            folder / "entries.csv", index=False
        )
        for i, (aff, neg, aff_points, neg_points) in enumerate(rounds):
            pd.DataFrame(
                [
                    {
                        "Pro": aff,
                        "Con": neg,
                        "Judge": "J",
                        "Win": "Pro",
                        "Pro\tPoints": aff_points,
                        "Con\tPoints": neg_points,
                    }
                ]
            ).to_csv(folder / f"{i:02}-round.csv", index=False)

    def test_debaters_carry_their_skill_to_a_new_partner(self):
        # Li wins with Cruz, then enters with Diaz. Ford and Gray, for
        # comparison, are both new and beat the same opponents.
        self.write_partner_tournament(
            "one",
            [("Alpha", "Cruz & Li", "AC"), ("Beta", "Moss & Nash", "BM")],
            [("AC", "BM", "SCruz\t28.5\tJLi\t28.6", "AMoss\t27.1\tBNash\t27.2")] * 3,
        )
        self.write_partner_tournament(
            "two",
            [
                ("Alpha", "Diaz & Li", "AD"),
                ("Gamma", "Ford & Gray", "GF"),
                ("Beta", "Hale & Ives", "BH"),
            ],
            [
                ("AD", "BH", "ADiaz\t28\tJLi\t28", "CHale\t28\tDIves\t28"),
                ("GF", "BH", "EFord\t28\tFGray\t28", "CHale\t28\tDIves\t28"),
            ],
        )
        (self.root / "config.json").write_text(
            json.dumps({"tournaments": {"one": "2026-09-01", "two": "2026-09-08"}})
        )

        TTTRankingSystem("config.json", "hspf").run("t_")

        rankings = pd.read_csv("output/t_full_rankings.csv").set_index("Name")
        self.assertGreater(
            rankings.loc["Diaz & Li", "Rating"],
            rankings.loc["Ford & Gray", "Rating"] + 50,
        )

    def test_last_season_is_the_starting_point(self):
        # Last season Bob beat Cara three times; this season they have no rounds
        # against each other, and both beat Alice once.
        previous = self.root / "archive" / "tournaments" / "fmt"
        write_tournament(
            previous,
            "old",
            [("Beta B", "Gamma C", "Aff"), ("Gamma C", "Beta B", "Neg"), ("Beta B", "Gamma C", "Aff")],
        )
        (self.root / "archive" / "config.json").write_text(json.dumps({"tournaments": ["old"]}))
        season = self.root / "tournaments" / "fmt"
        write_tournament(season, "new", [("Beta B", "Alpha A", "Aff"), ("Gamma C", "Alpha A", "Aff")])
        (self.root / "config.json").write_text(json.dumps({"tournaments": {"new": "2026-09-01"}}))

        seeded = TTTRankingSystem(
            "config.json", "fmt", previous_season=("archive/config.json", "archive/tournaments")
        )
        seeded.run("seeded_")
        rankings = pd.read_csv("output/seeded_full_rankings.csv").set_index("Name")
        self.assertGreater(rankings.loc["Bob", "Rating"], rankings.loc["Cara", "Rating"])
        # Win-rate statistics cover this season only.
        self.assertEqual(rankings.loc["Bob", "Matches"], 1)

    def test_returners_start_ahead_of_newcomers(self):
        # Bob and Cara split last season. This season Cara and Alice, who is
        # new, each beat Bob once.
        write_tournament(
            self.root / "archive" / "tournaments" / "fmt",
            "old",
            [("Beta B", "Gamma C", "Aff"), ("Gamma C", "Beta B", "Aff")],
        )
        (self.root / "archive" / "config.json").write_text(json.dumps({"tournaments": ["old"]}))
        write_tournament(
            self.root / "tournaments" / "fmt",
            "new",
            [("Alpha A", "Beta B", "Aff"), ("Gamma C", "Beta B", "Aff")],
        )
        (self.root / "config.json").write_text(json.dumps({"tournaments": {"new": "2026-09-01"}}))

        previous = ("archive/config.json", "archive/tournaments")
        TTTRankingSystem("config.json", "fmt", previous_season=previous).run("seeded_")

        rankings = pd.read_csv("output/seeded_full_rankings.csv").set_index("Name")
        self.assertGreater(rankings.loc["Cara", "Rating"], rankings.loc["Alice", "Rating"])


if __name__ == "__main__":
    unittest.main()
