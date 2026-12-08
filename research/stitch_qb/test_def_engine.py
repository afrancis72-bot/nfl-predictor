"""Run: python -m unittest -v test_def_engine   (synthetic data; proves code, not NFL skill)"""
import copy
import csv
import os
import tempfile
import unittest

import numpy as np

import def_engine as D
import qb_engine as Q

ALL = ("deep", "redzone", "rush", "wind", "personnel", "pressure")
LEVEL = ("level",)  # defenses differ overall only: qb_engine alone already captures this


def roster(T):
    return {f"{T}{p}{i}": p for p, k in (("WR", 3), ("TE", 1), ("RB", 2)) for i in range(k)}


MIXES = {"WR0": (.4, .25, .35), "WR1": (.7, .2, .1), "WR2": (.5, .3, .2),
         "TE0": (.7, .25, .05), "RB0": (.95, .04, .01), "RB1": (.95, .04, .01)}


def league(effects=(), seasons=3, weeks=12, teams=16, seed=1, evolve=None, deep=.3):
    """Defenses differ only in the named effects. With none, every defense is identical:
    the negative control. evolve=(team, season): that defense's yards allowed grow weekly."""
    rng, games = np.random.default_rng(seed), []
    on = {e: float(e in effects) for e in ALL + LEVEL}
    trait = {i: {e: rng.choice((-1, 1)) for e in ALL + LEVEL} for i in range(teams)}
    for s in range(2021, 2021 + seasons):
        for w in range(1, weeks + 1):
            order = rng.permutation(teams)
            for a, b in zip(order[::2], order[1::2]):
                wind, roof = float(rng.uniform(0, 25)), "outdoors" if rng.random() < .7 else "dome"
                spread = float(rng.normal(0, 6))
                for me, op, sp in ((a, b, spread), (b, a, -spread)):
                    T, tr = f"T{me}", trait[op]
                    windy = roof == "outdoors" and wind > 16
                    out = {"db": float(rng.choice((0, 0, .8, 1.6))), "front": 0.0}
                    recs = roster(T)
                    pre = D.AdvPregame(s, w, T, f"T{op}", f"{T}a", f"{T}b", recs, roof=roof,
                                       wind=wind, temp=60.0, spread=sp, out=out)
                    l = Q.QBLine(plays=int(rng.normal(62, 6)))
                    g = D.AdvGame(pre, {f"{T}a": l})
                    l.dropbacks = int(rng.binomial(l.plays, .6))
                    l.sacks = int(rng.binomial(l.dropbacks, .065))
                    g.hits = {f"{T}a": int(rng.binomial(
                        l.dropbacks, .16 * np.exp(.5 * on["pressure"] * tr["pressure"])))}
                    l.scrambles = int(rng.binomial(l.dropbacks - l.sacks, .06))
                    l.scramble_yards = float(7 * l.scrambles)
                    rush = l.plays - l.dropbacks
                    l.carries = int(rng.binomial(rush, .06))
                    l.carry_yards = float(3 * l.carries)
                    l.untargeted = int(rng.binomial(l.attempts, .05))
                    tg = rng.multinomial(l.attempts - l.untargeted, (.27, .2, .13, .2, .12, .08))
                    up = .05 * w if evolve == (f"T{op}", s) else 0
                    for (r, _), k in zip(recs.items(), tg):
                        if not k:
                            continue
                        v = [int(k), 0, 0.0, 0]
                        for cell, kk, c0, y0 in zip(("short", "mid", "deep"),
                                                    rng.multinomial(k, MIXES[r[len(T):]]),
                                                    (.74, .58, .38), (7, 16, 32)):
                            if not kk:
                                continue
                            c = c0 * np.exp(deep * on["deep"] * tr["deep"] * (cell == "deep")
                                            - .2 * on["wind"] * windy
                                            + .12 * on["level"] * tr["level"]
                                            - .12 * on["pressure"] * tr["pressure"])
                            ca = int(rng.binomial(kk, min(c, .97)))
                            my = y0 * np.exp(.15 * on["personnel"] * out["db"] + up)
                            yd = float(np.rint(rng.gamma(2 * ca, my / 2))) if ca else 0.0
                            g.depth.setdefault((f"{T}a", r), {})[cell] = [int(kk), ca, yd]
                            v[1] += ca
                            v[2] += yd
                        for zone, kk, p0 in zip(("1 in5", "2 in10", "3 in20", "4 open"),
                                                rng.multinomial(v[1], (.05, .05, .1, .8)),
                                                (.6, .4, .2, .02)):
                            if kk:
                                p = p0 * np.exp(.4 * on["redzone"] * tr["redzone"]
                                                * (zone != "4 open"))
                                td = int(rng.binomial(kk, min(p, .95)))
                                g.rz_pass.setdefault((f"{T}a", r), {})[zone] = [int(kk), td]
                                v[3] += td
                        l.targets[r] = v
                    l.ints = int(rng.binomial(l.attempts - l.rec(1), .07))
                    for r, k in zip(("RB0", "RB1"), rng.multinomial(rush - l.carries, (.65, .35))):
                        ex = int(rng.binomial(k, .11 * np.exp(.3 * on["rush"] * tr["rush"])))
                        exy = float(16 * ex)
                        base = float(np.rint(rng.normal(2.8 * (k - ex) *
                                                       (1 + .15 * on["rush"] * tr["rush"]),
                                                       2.5 * np.sqrt(max(k - ex, 1)))))
                        td = int(rng.binomial(k, .03))
                        if k:
                            g.runners[T + r] = [int(k), base + exy, ex, exy, td]
                            g.rz_rush[T + r] = {"4 open": [int(k), td]}
                    if l.carries + l.scrambles:
                        g.rz_rush[f"{T}a"] = {"4 open": [l.carries + l.scrambles, 0]}
                    games.append(g)
    return games


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = league(ALL)
        cls.plain = D.AdvEngine().fit(cls.games)
        cls.adv = cls.plain.clone().fit_layers(D.candidates())
        cls.pre = copy.deepcopy(cls.games[-1].pre)
        cls.pre.season += 1
        cls.pre.week = 1

    def check(self, s):
        qs, rs = s["qbs"].values(), s["receivers"].values()
        for a, b in (("completions", "receptions"), ("pass_yards", "rec_yards"),
                     ("pass_tds", "rec_tds")):
            np.testing.assert_array_equal(sum(q[a] for q in qs), sum(r[b] for r in rs))
        self.assertTrue((sum(r["targets"] for r in rs) <= sum(q["attempts"] for q in qs)).all())
        for r in rs:
            self.assertTrue((r["rec_tds"] <= r["receptions"]).all())
            self.assertTrue((r["receptions"] <= r["targets"]).all())
        run = s["runners"].values()
        np.testing.assert_array_equal(sum(r["rb_carries"] for r in run), s["other_carries"])
        for r in run:
            self.assertTrue((r["rb_tds"] <= r["rb_carries"]).all())
            self.assertTrue((r["explosive"] <= r["rb_carries"]).all())

    def test_reconciles(self):
        self.check(self.adv.simulate(self.pre, 4000))
        self.check(self.adv.simulate(
            self.pre, 4000, plays=70, dropback=.7, shares={r: .4 for r in self.pre.active},
            rec_rates={next(iter(self.pre.active)): dict(catch=.9, ypc=15, ptd=.5)}))

    def test_no_layers_is_exactly_qb_engine(self):
        """The comparison arm really is the module Glitch already validated."""
        mine = self.plain.simulate(self.pre, 500, 3)
        theirs = Q.QBEngine().fit(self.games).simulate(self.pre, 500, 3)
        for q in theirs["qbs"]:
            for s in theirs["qbs"][q]:
                np.testing.assert_array_equal(mine["qbs"][q][s], theirs["qbs"][q][s])

    def test_no_double_counting(self):
        """If qb_engine already predicts the results exactly, defense must learn nothing."""
        r = D.Layer("binom", ("trend",))
        r.hp["trend"] = [8, 1.0, 1.0]
        for w in range(1, 30):
            r.absorb([({"trend": "X"}, 100, 30)], [.3], (2021, w))
        self.assertAlmostEqual(r.boost({"trend": "X"}, (2021, 30)), 1.0)

    def test_no_double_counting_when_base_adapts(self):
        """qb_engine already learns overall defense, so re-learning it must not hurt."""
        t = D.select(league(LEVEL, seed=51), [2023], {("catch", "depth"), ("catch", "trend")})
        print("\nlevel-only league:", t)
        for r in t:
            self.assertFalse(r["keep"])
            self.assertGreater(r["gain"], -8)

    def test_opponent_adjusted(self):
        """Same 60% allowed: good if 70% was expected, bad if 50% was."""
        r = D.Layer("binom", ("trend",))
        r.hp["trend"] = [8, 1.0, 1.0]
        r.absorb([({"trend": "faced stars"}, 100, 60), ({"trend": "faced scrubs"}, 100, 60)],
                 [.7, .5], (2021, 1))
        f = lambda d: r.boost({"trend": d}, (2021, 2))
        self.assertLess(f("faced stars"), 1)
        self.assertGreater(f("faced scrubs"), 1)

    def test_depth_is_player_specific(self):
        """A defense weak deep must help a deep receiver more than a short one."""
        m = D.Mix("binom")
        m.names = ["deep", "short"]
        m.h = {"deep": .6, "short": 1.2}
        m.pos = {("WR", "deep"): .3, ("WR", "short"): .7}
        t = (2021, 5)
        m.share.hp["ent"] = [8, 1.0, 1.0]
        m.share.state["ent"] = {("burner", "deep"): (60, 20, *t), ("slot", "deep"): (2, 20, *t)}
        m.perf.hp["defcell"] = [8, 1.0, 1.0]
        m.perf.state["defcell"] = {("X", "deep"): (60, 30, *t)}
        f = lambda e: m.boost(dict(pos="WR", ent=e, opp="X"), t)
        self.assertGreater(f("burner"), f("slot") + .1)
        self.assertGreater(f("slot"), 1)

    def test_unknown_context_is_neutral(self):
        p = Q.Pregame(self.pre.season, 1, self.pre.team, "NEW", self.pre.starter, "z",
                      self.pre.active)
        c = self.adv._ctx(p, p.starter, "start", next(iter(p.active)), "WR")
        for k in ("wx", "script", "dbout", "frontout", "pressure"):
            self.assertIsNone(c[k])
        self.check(self.adv.simulate(p, 500))

    def test_late_injury_news_ignored(self):
        snaps = {"cb": ("db", .9), "edge": ("front", .7)}
        rep = [("cb", "out", 10), ("edge", "out", 99), ("cb", "in", 50)]
        self.assertEqual(D.missing_share(snaps, rep, 20), {"db": .9, "front": 0.0})
        self.assertEqual(D.missing_share(snaps, rep, 60), {"db": 0.0, "front": 0.0})
        self.assertIsNone(D.missing_share(snaps, rep, 5))

    def test_finds_real_effects(self):
        t = D.select(league(ALL, seasons=4, seed=11), [2023, 2024])
        k = D.kept(t)
        print("\nkept with real effects:", sorted(k))
        # Planted but NOT reliably found at this sample size: 30% deep weakness (position
        # defense absorbs most of it) and injuries (misses the 52-candidate correction).
        self.assertTrue({("catch", "environment"), ("ptd", "redzone")} <= k)

    def test_finds_strong_depth_effect(self):
        t = D.select(league(("deep",), seasons=4, seed=12, deep=.8), [2023, 2024],
                     {("catch", "depth")})
        print("strong depth effect:", t)
        self.assertTrue(t[0]["keep"])

    def test_negative_control_identical_defenses(self):
        bad = []
        for seed in (21, 22, 23):
            bad += sorted(D.kept(D.select(league((), seasons=3, seed=seed), [2023])))
        print("\nkept with NO real effects (3 leagues x", len(D.candidates()), "candidates):", bad)
        self.assertLessEqual(len(bad), 1)

    def test_negative_control_shuffled_defenses(self):
        """Real effects, but defense labels scrambled: identity-based effects must die."""
        g = league(("deep", "redzone", "rush"), seed=31)
        rng = np.random.default_rng(0)
        for x in g:
            x.pre.opp = f"T{rng.integers(16)}"
        k = D.kept(D.select(g, [2023]))
        print("\nkept with shuffled defenses:", sorted(k))
        self.assertLessEqual(len(k), 1)

    def test_future_poison(self):
        g1 = league(ALL, seasons=2)
        g2 = copy.deepcopy(g1)
        rng = np.random.default_rng(0)
        for g in g2:
            if g.pre.season == 2022 and g.pre.week >= 6:
                for (q, r), cells in g.depth.items():
                    for v in cells.values():
                        v[2] = float(rng.integers(0, 300))
                    g.qbs[q].targets[r][2] = sum(v[2] for v in cells.values())
                for v in g.runners.values():
                    v[1] += float(rng.integers(0, 200))
        a, _ = D.walk_forward(g1, 2022, D.candidates(), 60)
        b, _ = D.walk_forward(g2, 2022, D.candidates(), 60)
        pick = lambda rows, f: [r["mean"] for r in rows if f(r["week"][1])]
        self.assertEqual(pick(a, lambda w: w <= 6), pick(b, lambda w: w <= 6))
        self.assertNotEqual(pick(a, lambda w: w > 6), pick(b, lambda w: w > 6))

    def test_frozen_defense_does_not_move(self):
        e = self.adv.clone()
        t = (2024, 1)
        e.freeze_def(t)
        perf = e.rates["catch"].mix.perf
        before = perf._factor("defcell", (self.pre.opp, "deep"), t)
        wk = copy.deepcopy([g for g in self.games if (g.pre.season, g.pre.week) == (2023, 12)])
        for g in wk:
            g.pre.season, g.pre.week = 2024, 1
        e.observe(wk)
        self.assertEqual(before, perf._factor("defcell", (self.pre.opp, "deep"), (2024, 2)))

    def test_evolution(self):
        g = league((), seasons=3, seed=41, evolve=("T3", 2023))
        e = D.AdvEngine().fit([x for x in g if x.pre.season < 2023])
        r = D.evolution(e, [x for x in g if x.pre.season == 2023])
        real = [(x["component"], x["defense"]) for x in r if x["real"]]
        print("\nevolution flagged:", real)
        self.assertIn(("ypc", "T3"), real)
        self.assertLessEqual(len(real), 3)

    def test_blame(self):
        wk = [g for g in self.games if (g.pre.season, g.pre.week) == (2023, 12)]
        b = self.adv.blame(wk)
        self.assertTrue(b and all({"who", "effect", "multiplier", "gain"} <= set(x) for x in b))

    def test_rejects_inconsistent_cells(self):
        g = copy.deepcopy(self.games[0])
        next(iter(g.runners.values()))[0] += 1
        with self.assertRaises(ValueError):
            g.validate()

    def test_loader(self):
        base = dict(game_id="g", posteam="A", defteam="B", season="2024", week="1",
                    home_team="B", spread_line="3", roof="outdoors", wind="12", temp="NA")
        acts = [dict(play_type="pass", pass_attempt="1", passer_player_id="q", air_yards="25",
                     receiver_player_id="w", complete_pass="1", passing_yards="30",
                     yardline_100="50"),
                dict(play_type="pass", pass_attempt="1", passer_player_id="q", air_yards="3",
                     receiver_player_id="w", complete_pass="1", passing_yards="4",
                     pass_touchdown="1", yardline_100="4", qb_hit="1"),
                dict(play_type="pass", pass_attempt="1", sack="1", passer_player_id="q"),
                dict(play_type="run", rush_attempt="1", rusher_player_id="r",
                     rushing_yards="15", yardline_100="60"),
                dict(play_type="run", rush_attempt="1", rusher_player_id="q",
                     rushing_yards="2", rush_touchdown="1", yardline_100="2")]
        cols = list(base) + ["play_id", "play_type", "pass_attempt", "sack", "qb_scramble",
                             "rush_attempt", "complete_pass", "interception", "passing_yards",
                             "rushing_yards", "pass_touchdown", "rush_touchdown",
                             "two_point_attempt", "passer_player_id", "receiver_player_id",
                             "rusher_player_id", "air_yards", "yardline_100", "qb_hit"]
        with tempfile.TemporaryDirectory() as d:
            f1, f2 = os.path.join(d, "p.csv"), os.path.join(d, "r.csv")
            with open(f1, "w", newline="") as fh:
                w = csv.DictWriter(fh, cols, restval="")
                w.writeheader()
                for i, a in enumerate(acts):
                    w.writerow(dict(base, play_id=i, **a))
            with open(f2, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["season", "week", "team", "gsis_id", "position", "status"])
                for i, p in (("q", "QB"), ("w", "WR"), ("r", "RB")):
                    w.writerow([2024, 1, "A", i, p, "ACT"])
            (g,) = D.load_nflverse([f1], [f2], {("g", "A"): "q"},
                                   {(2024, 1, "B"): {"db": .9, "front": 0}})
        self.assertEqual(g.depth["q", "w"], {"deep": [1, 1, 30.0], "short": [1, 1, 4.0]})
        self.assertEqual(g.rz_pass["q", "w"], {"4 open": [1, 0], "1 in5": [1, 1]})
        self.assertEqual(g.runners, {"r": [1, 15.0, 1, 15.0, 0]})
        self.assertEqual(g.rz_rush["q"], {"1 in5": [1, 1]})
        self.assertEqual((g.hits, g.pre.spread, g.pre.temp, g.pre.out["db"]),
                         ({"q": 2}, -3.0, None, .9))


if __name__ == "__main__":
    unittest.main()