"""Works out which debaters are in each partnership.

Entries only give surnames ("Li & Patel"), and teammates often share one, so
first initials come from the speaker names in the points columns ("ALi 28.5").
"""

import re
import unicodedata
from collections import Counter, defaultdict

SIDE_COLUMNS = {"Aff": ("aff", "pro"), "Neg": ("neg", "con")}
# One speaker in a points cell: a name, then one score per judge.
SPEAKER = re.compile(r"([^\W\d_][^\d]*?)\s+\d")


def normalize_surname(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", ascii_name.lower())


def points_column(columns, side: str) -> str | None:
    """The speaker points column for "Aff" or "Neg", if the round has one."""
    for column in columns:
        if "Points" in column and column.lower().startswith(SIDE_COLUMNS[side]):
            return column
    return None


def parse_speakers(cell) -> set:
    """Reads "ALi 28.5 BPatel 28.1" as {("a", "li"), ("b", "patel")}."""
    speakers = set()
    for name in SPEAKER.findall(str(cell)):
        name = name.strip()
        surname = normalize_surname(name[1:])
        if surname:
            speakers.add((normalize_surname(name[0]), surname))
    return speakers


def _initials(surnames: list, speakers: Counter) -> list:
    """The most common first initial seen for each surname, or None."""
    # Most common first, with ties in a fixed order so every run agrees.
    by_count = sorted(speakers.items(), key=lambda item: (-item[1], item[0]))
    if surnames[0] == surnames[1]:
        ranked = [i for (i, name), _ in by_count if name == surnames[0]]
        return sorted(ranked[:2]) if len(ranked) >= 2 else [None, None]
    initials = []
    for surname in surnames:
        exact = [i for (i, name), _ in by_count if name == surname]
        # Tabroom shortens some long names in one place but not the other. Skip
        # names that are exactly the partner's, as with Li & Liu.
        shortened = [
            i
            for (i, name), _ in by_count
            if name not in surnames and (name.startswith(surname) or surname.startswith(name))
        ]
        initials.append(next(iter(exact + shortened), None))
    return initials


def _name_key(name: str) -> tuple:
    """"Ike Song" -> ("i", "song"), matching how speaker points list debaters."""
    first, _, surname = name.strip().partition(" ")
    return normalize_surname(first)[:1], normalize_surname(surname)


def identify_debaters(
    partnerships: dict,
    speakers: dict,
    attendance: dict,
    transfers: list = (),
    namesakes: list = (),
) -> dict:
    """Maps each partnership's hash to the ids of its two debaters.

    A debater is a first initial and surname at one school. When that can't be
    pinned down, the debater gets an id used only in that partnership, so
    results are never shared between people who might be different. Names never
    link debaters across schools, because the same name at two schools is usually
    two people; list real moves in transfers.

    Args:
        partnerships: hash -> (school, entry)
        speakers: hash -> Counter of (initial, surname) from points columns
        attendance: tournament -> hashes entered there
        transfers: {"name", "from", "to"} for each debater who changed schools
        namesakes: {"school", "name", "partners"} for teammates who share a first
            initial and surname. The partners' surnames pick out one of the two;
            the other keeps every partnership not listed.
    """
    moved = {(t["to"], *_name_key(t["name"])): t["from"] for t in transfers}
    second_person = {
        (n["school"], *_name_key(n["name"]), normalize_surname(partner))
        for n in namesakes
        for partner in n["partners"]
    }

    parsed = {}
    for player_hash, (school, entry) in partnerships.items():
        surnames = [normalize_surname(name) for name in str(entry).split("&")]
        if len(surnames) == 2 and all(surnames):
            initials = _initials(surnames, speakers.get(player_hash, Counter()))
            parsed[player_hash] = [
                (school, initial, surname) for initial, surname in zip(initials, surnames)
            ]

    # Without speaker points, use the only debater known by that surname there.
    known = defaultdict(set)
    for school, initial, surname in (key for keys in parsed.values() for key in keys):
        if initial is not None:
            known[school, surname].add(initial)
    for player_hash, keys in parsed.items():
        parsed[player_hash] = [
            (school, *known[school, surname], surname)
            if initial is None and len(known[school, surname]) == 1
            else (school, initial, surname)
            for school, initial, surname in keys
        ]
        # Two partners can't be the same person.
        if parsed[player_hash][0] == parsed[player_hash][1]:
            parsed[player_hash] = keys

    for player_hash, keys in parsed.items():
        resolved = []
        for key, partner in zip(keys, reversed(keys)):
            if (*key, partner[2]) in second_person:
                key = (*key, "2")
            elif key in moved:
                key = (moved[key], *key[1:])
            resolved.append(key)
        parsed[player_hash] = resolved

    # Nobody debates twice at one tournament: the same id in two entries there
    # belongs to two people, and we can't tell which of them is in each partnership.
    shared = set()
    for hashes in attendance.values():
        seen = Counter(key for h in set(hashes) for key in parsed.get(h, []))
        shared |= {key for key, count in seen.items() if count > 1}

    ids = {}
    for player_hash in partnerships:
        own = [f"{player_hash}/1", f"{player_hash}/2"]
        keys = parsed.get(player_hash)
        if keys:
            for i, key in enumerate(keys):
                if key[1] is not None and key not in shared:
                    own[i] = "/".join(map(str, key))
        ids[player_hash] = own
    return ids


def merge_counters(*sources: dict) -> dict:
    merged = defaultdict(Counter)
    for source in sources:
        for key, counter in source.items():
            merged[key].update(counter)
    return merged
