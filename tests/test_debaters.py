import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from debaters import identify_debaters, parse_speakers


class IdentifyDebatersTest(unittest.TestCase):
    def test_reads_speakers_with_one_score_per_judge(self):
        cell = "AAnadil\t\t28.2\t\tJGonzalez Arce\t28.7 28.5 29"
        self.assertEqual(parse_speakers(cell), {("a", "anadil"), ("j", "gonzalezarce")})

    def identify(self, entries, speakers, attendance, schools={}, **known):
        return identify_debaters(
            {key: (schools.get(key, "Alpha"), entry) for key, entry in entries.items()},
            {key: Counter(names) for key, names in speakers.items()},
            attendance,
            **known,
        )

    def test_links_a_debater_across_partners_but_not_a_teammate_with_the_same_surname(self):
        ids = self.identify(
            {"x": "Cruz & Li", "y": "Diaz & Li", "z": "Ellis & Li"},
            {
                "x": [("s", "cruz"), ("j", "li")],
                "y": [("a", "diaz"), ("j", "li")],
                "z": [("r", "ellis"), ("k", "li")],
            },
            {"one": {"x", "z"}, "two": {"y", "z"}},
        )
        self.assertEqual(ids["x"][1], ids["y"][1])
        self.assertNotEqual(ids["x"][1], ids["z"][1])

    def test_partner_whose_surname_starts_the_other_keeps_their_own_initial(self):
        ids = self.identify(
            {"x": "Li & Liu", "y": "Cruz & Li"},
            {"x": [("m", "liu"), ("t", "li")], "y": [("s", "cruz"), ("t", "li")]},
            {"one": {"x"}, "two": {"y"}},
        )
        self.assertEqual(ids["x"][0], ids["y"][1])
        self.assertNotEqual(ids["x"][1], ids["y"][1])

    def test_same_name_in_two_entries_at_one_tournament_is_two_people(self):
        ids = self.identify(
            {"x": "Cruz & Li", "y": "Diaz & Li"},
            {"x": [("s", "cruz"), ("j", "li")], "y": [("a", "diaz"), ("j", "li")]},
            {"one": {"x", "y"}},
        )
        self.assertNotEqual(ids["x"][1], ids["y"][1])

    def test_links_a_debater_across_schools_only_when_listed_as_a_transfer(self):
        entries = {"x": "Cruz & Li", "y": "Diaz & Li"}
        speakers = {"x": [("s", "cruz"), ("j", "li")], "y": [("a", "diaz"), ("j", "li")]}
        attendance = {"one": {"x"}, "two": {"y"}}
        schools = {"y": "Beta"}
        ids = self.identify(entries, speakers, attendance, schools)
        self.assertNotEqual(ids["x"][1], ids["y"][1])

        ids = self.identify(
            entries,
            speakers,
            attendance,
            schools,
            transfers=[{"name": "Jo Li", "from": "Alpha", "to": "Beta"}],
        )
        self.assertEqual(ids["x"][1], ids["y"][1])

    def test_namesakes_are_told_apart_by_partner(self):
        entries = {"x": "Cruz & Li", "y": "Diaz & Li", "z": "Ellis & Li"}
        speakers = {
            "x": [("s", "cruz"), ("j", "li")],
            "y": [("a", "diaz"), ("j", "li")],
            "z": [("r", "ellis"), ("j", "li")],
        }
        ids = self.identify(
            entries,
            speakers,
            {"one": {"x", "y"}, "two": {"z"}},
            namesakes=[{"school": "Alpha", "name": "Jo Li", "partners": ["Diaz"]}],
        )
        self.assertEqual(ids["x"][1], ids["z"][1])
        self.assertNotEqual(ids["x"][1], ids["y"][1])

    def test_without_speaker_points_links_only_an_unambiguous_surname(self):
        speakers = {"x": [("s", "cruz"), ("j", "li")]}
        entries = {"x": "Cruz & Li", "y": "Diaz & Li"}
        ids = self.identify(entries, speakers, {"one": {"x"}, "two": {"y"}})
        self.assertEqual(ids["x"][1], ids["y"][1])

        entries["z"] = "Ellis & Li"
        speakers["z"] = [("r", "ellis"), ("k", "li")]
        ids = self.identify(entries, speakers, {"one": {"x", "z"}, "two": {"y"}})
        self.assertNotIn(ids["y"][1], (ids["x"][1], ids["z"][1]))


if __name__ == "__main__":
    unittest.main()
