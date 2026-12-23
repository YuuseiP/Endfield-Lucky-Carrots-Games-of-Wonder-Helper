"""What people score: the round summaries of 20 recorded games, read off the screen.

Source: public recordings of the event (the video ids are in docs/RULES.md); names are left out. Seat 0 is the person
who recorded, 1 to 3 the opponents. One line per game: rounds separated by "|", each "round: seat score[*][x] hp ...":
* bust, x eliminated by this round, hp what is left after it. "a" after the seat marks a seat the game itself played
(the person had left). "?" is a value the recording hides.
"own1" was played with an early version of the helper, against three people, and is no upload: nobody chose it for its
result. Of its last round only the winner was noted.
"""
from __future__ import annotations

import re

GAMES = {
    "anim": "7: 0 66 2, 1 48 2 | 8: 0 52 2, 1 45x 0",
    "best": "1: 0 21 10, 1 21 10, 2 20 9, 3 20 9 | 2: 0 22 10, 1 21 8, 2 18 7, 3 23* 7 | 3: 0 30 10, 2 22 6, 3 18 5, 1 26* 6 | "
            "4: 0 30 10, 2 27 3, 1 26 3, 3 34* 2 | 5: 0 40 10, 2 30x 0, 3 45*x 0, 1 26*x 0",
    "big2": "8: 0 82 2, 1 66x 0",
    "cap19": "6: 0 57 5, 1 27 3, 2 45*x 0 | 7: 0 52 5, 1 28x 0",
    "casual": "9: 1 91 2, 0 46 1",
    "d50": "7: 0 66 2, 1a 57*x 0",
    "dbh": "1: 3 12 10, 1 27* 9, 0 27* 9, 2 24* 9 | 2: 0 21 9, 3 19 8, 2 19 7, 1 28* 7 | 3: 3 20 8, 2 20 7, 0 19 7, 1 28* 5 | "
           "4: 1 27 5, 2 27 7, 0 33* 4, 3 30* 5 | 5: 2 38 7, 0 35 1, 3 31 2, 1 31 2 | 6: 1 35 2, 0 41*x 0, 2 34* 4, 3 35*x 0",
    "empty": "1: 1 21 10, 2 20 9, 0 17 9, 3 28* 9 | 2: 1 19 10, 0 18 7, 2a 14 7, 3 26* 7 | 3: 0 23 7, 2a 20 5, 1 31* 8, 3 22* 5 | "
             "4: 1 30 8, 0 26 4, 3 23 2, 2a 18 2 | 5: 1 41 8, 0 33 1, 2a 26x 0, 3 28*x 0 | 6: 1 54 8, 0 42x 0",
    "etch": "4: 0 34 10, 1 26 5, 2a 28* 2, 3a 26* 2 | 6: 0 54 10, 1 34*x 0",
    "flush": "1: 1 21 10, 0 20 9, 2 17 9, 3 28* 9 | 2: 3 22 9, 2 19 7, 0 15 7, 1 29* 8 | 3: 3 27 9, 0 25 5, 2 20 5, 1 28* 6 | "
             "4: 0 30 5, 1 23 3, 2 21 2, 3 31* 6 | 5: 0 38 5, 2 34x 0, 3 34 3, 1 31x 0 | 6: 3 46 3, 0 44 2 | 7: 0 66 2, 3 43*x 0",
    "game6": "1: 1 21 10, 2 20 9, 0 15 9, 3 25* 9 | 2: 3 21 9, 0 20 7, 2 18 7, 1 18 8 | 3: 2 31 7, 1 25 6, 0 23 5, 3 22 7 | "
             "4: 0 41 5, 2 33 4, 1 31 3, 3 29* 4 | 5: 0 39 5, 2 36 1, 1 34x 0, 3 28* 1 | 6: 0 45 5, 2 41x 0, 3 32x 0",
    "inf": "5: 0 42 5, 1 38 1, 2 30* 5, 3a 23*x 0 | 6: 0 46 5, 1 53*x 0, 2 31* 3 | 7: 0 81 5, 2a 26x 0",
    "inf2": "6: 1 78 4, 0 23x 0, 2 67*x 0",
    "own1": "1: 1 21 10, 2 18 9, 0 17 9, 3 23* 9 | 2: 1 24 10, 3 35* 7, 0 29* 7, 2 25* 7 | 3: 3 24 7, 0 20 5, 1 30* 8, 2 26* 5 | "
            "4: 1 26 8, 2 26 5, 3 34* 4, 0 27* 2 | 5: 1 45 8",
    "rose": "5: 0 33 8, 1 30 1, 2 25 1, 3a 0x 0 | 6: 1 43 1, 0 39 5, 2 30*x 0 | 7: 0 39 5, 1 25*x 0",
    "s118": "7: 0 118 8, 1 47x 0",
    "sky": "1: 1 21 10, 0 20 9, 2 20 9, 3 19 9 | 2: 2 19 9, 3 19 9, 0 16 7, 1 24* 8 | 3: 0 27 7, 1 23 6, 3 21 7, 2 18 7 | "
           "4: 3 33 7, 0 30 4, 1 27 3, 2 24 4 | 5: 3 37 7, 2 32 1, 1 30x 0, 0 26* 1",
    "spade": "1: 1 20 10, 0 23* 9, 2 22* 9, 3 22* 9 | 2: 2 23 9, 1 20 8, 0 19 7, 3 27* 7 | 3: 2 29 9, 3 21 5, 0 34* 5, 1 25* 6 | "
             "4: 2 36 9, 3 30 2, 0 30 2, 1 25 3 | 5: 0 38 2, 2 32 6, 1 29x 0, 3 29*x 0 | 6: 0 43 2, 2 36 3 | 7: 0 49 2, 2 41x 0",
    "two7": "9: 1a 48 2, 0 48 7 | 10: 1a 48 2, 0 48 7 | 11: 0 48 7, 1a 20x 0",
    "zc": "1: 1 20 10, 2 18 9, 0 26* 9, 3 22* 9 | 2: 2 22 9, 0 21 7, 1 20 8, 3 13 7 | 3: 1 23 8, 0 18 5, 3 13 5, 2 24* 7 | "
          "4: 2 33* 4, 0 27* 2, 1 26* 5, 3 ?* 2 | 5: 2 31 4, 0 28x 0, 3 26x 0, 1 ? 2 | 6: 2 40 4, 1 22x 0",
}


def rows():
    """(game, seat, played by the game, round, score or None, bust, out, hp left)"""
    out = []
    for g, text in GAMES.items():
        for part in text.split("|"):
            rnd, seats = part.split(":")
            for s in seats.split(","):
                seat, ai, score, bust, gone, hp = re.fullmatch(r"\s*(\d)(a?) (\d+|\?)(\*?)(x?) (\d+)\s*", s).groups()
                out.append((g, int(seat), bool(ai), int(rnd), None if score == "?" else int(score), bool(bust), bool(gone), int(hp)))
    return out


# whether the recorder came first; None: the recording ends before the game does
WON = {"anim": True, "best": True, "big2": True, "cap19": True, "casual": None, "d50": True, "dbh": False, "empty": False,
       "etch": True, "flush": True, "game6": True, "inf": True, "inf2": False, "own1": False, "rose": True, "s118": True, "sky": None,
       "spade": True, "two7": True, "zc": False}
