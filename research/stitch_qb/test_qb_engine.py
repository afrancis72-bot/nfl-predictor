"""Run: python -m unittest -v test_qb_engine   (synthetic data; proves code, not NFL skill)"""
import copy
import csv
import os
import tempfile
import unittest

import numpy as np

import qb_engine as Q


def roster(T):
    return {f"{T}{p}{i}": p for p, k in (("WR", 3), ("TE", 1), ("RB", 2)) for i in range(k)}


def league(seasons=3, weeks=12, teams=12, drift=0.0, seed=1, qb_sd=0.06):
    """Synthetic league. drift = weekly change in QB skill; some starters exit or sit.
    qb_sd=0 makes every QB identical (negative control)."""
    rng = np.random.default_rng(seed)
    sk = {}

    def skill(q):
        return sk.setdefault(q, dict(
            c=rng.normal(0, qb_sd), y=rng.normal(0, qb_sd * 2),
            run=rng.uniform(.02, .12) if qb_sd else .06,
            te=rng.uniform(.6, 1.8) if qb_sd else 1.0))
    games = []
    for s in range(2021, 2021 + seasons):
        for w in range(1, weeks + 1):
            order = rng.permutation(teams)
            for a, b in zip(order[::2], order[1::2]):
                for me, op in ((a, b), (b, a)):
                    T = f"T{me}"
                    st, bk = (f"{T}b", f"{T}a") if rng.random() < .1 else (f"{T}a", f"{T}b")
                    recs = roster(T)
                    total = int(rng.normal(62, 7))
                    cut = int(total * rng.uniform(.2, .9)) if rng.random() < .08 else total
                    qbs = {}
                    for q, n in ((st, cut), (bk, total - cut)):
                        if n <= 0:
                            continue
                        k, l = skill(q), Q.QBLine(plays=n)
                        l.dropbacks = int(rng.binomial(n, .6))
                        l.sacks = int(rng.binomial(l.dropbacks, .065))
                        l.scrambles = int(rng.binomial(l.dropbacks - l.sacks, k["run"]))
                        if l.scrambles:
                            l.scramble_yards = float(np.rint(rng.normal(7 * l.scrambles, 5)))
                        l.carries = int(rng.binomial(n - l.dropbacks, k["run"]))
                        if l.carries:
                            l.carry_yards = float(np.rint(rng.normal(3 * l.carries, 4)))
                        l.rush_tds = int(rng.binomial(l.carries + l.scrambles, .05))
                        l.untargeted = int(rng.binomial(l.attempts, .05))
                        p = np.array([.27, .2, .13, .2 * k["te"], .12, .08])
                        tg = rng.multinomial(l.attempts - l.untargeted, p / p.sum())
                        for r, t in zip(recs, tg):
                            ca = int(rng.binomial(t, np.clip(.66 + k["c"], .3, .9)))
                            yd = float(np.rint(rng.gamma(ca * 1.5, 11 * np.exp(k["y"]) / 1.5))) \
                                if ca else 0.0
                            if t:
                                l.targets[r] = [int(t), ca, yd, int(rng.binomial(ca, .065))]
                        l.ints = int(rng.binomial(l.attempts - l.rec(1), .07))
                        qbs[q] = l
                    games.append(Q.TeamGame(Q.Pregame(s, w, T, f"T{op}", st, bk, recs), qbs))
            for k in sk.values():
                k["c"] = float(np.clip(k["c"] + rng.normal(0, drift), -.2, .2))
                k["y"] = float(np.clip(k["y"] + rng.normal(0, 2 * drift), -.5, .5))
    return games


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = league()
        cls.eng = Q.QBEngine().fit(cls.games)
        cls.pre = Q.Pregame(2024, 1, "T1", "T2", "T1a", "T1b", roster("T1"))

    def check(self, s):
        qs, rs = s["qbs"].values(), s["receivers"].values()
        for a, b in (("completions", "receptions"), ("pass_yards", "rec_yards"),
                     ("pass_tds", "rec_tds")):
            np.testing.assert_array_equal(sum(q[a] for q in qs), sum(r[b] for r in rs))
        self.assertTrue((sum(r["targets"] for r in rs) <= sum(q["attempts"] for q in qs)).all())
        np.testing.assert_array_equal(sum(q["plays"] for q in qs), s["plays"])
        for r in rs:
            self.assertTrue((r["rec_tds"] <= r["receptions"]).all())
            self.assertTrue((r["receptions"] <= r["targets"]).all())
            self.assertTrue((r["rec_yards"][r["receptions"] == 0] == 0).all())
        for q in qs:
            self.assertTrue((q["ints"] + q["completions"] <= q["attempts"]).all())
            self.assertTrue((q["attempts"] + q["sacks"] <= q["dropbacks"]).all())
            self.assertTrue((q["rush_tds"] <= q["carries"]).all())
        self.assertTrue((s["other_carries"] >= 0).all())

    def test_every_simulation_reconciles(self):
        self.check(self.eng.simulate(self.pre, 5000))

    def test_reconciles_with_engine_hooks_and_bad_shares(self):
        # external shares summing to 2.4 must not create extra targets
        self.check(self.eng.simulate(
            self.pre, 5000, plays=70, dropback=.7, shares={r: .4 for r in self.pre.active},
            rec_rates={"T1WR0": dict(catch=1.3, ypc=15, ptd=.9)}))

    def test_allocate_is_exact(self):
        rng = np.random.default_rng(0)
        tot = rng.integers(0, 50, 5000)
        np.testing.assert_array_equal(Q.allocate(rng, tot, [.9, .8, .7], .02).sum(1), tot)

    def test_simulation_matches_history(self):
        s = [self.eng.simulate(g.pre, 400, i) for i, g in enumerate(self.games[-60:])]
        for stat in ("attempts", "pass_yards"):
            sim = np.mean([sum(q[stat].mean() for q in x["qbs"].values()) for x in s])
            real = np.mean([sum(l.stats()[stat] for l in g.qbs.values()) for g in self.games])
            self.assertLess(abs(sim / real - 1), .06, stat)

    def test_future_poison(self):
        g1 = league(seasons=2)
        g2 = copy.deepcopy(g1)
        rng = np.random.default_rng(9)
        for g in g2:
            if g.pre.season == 2022 and g.pre.week >= 6:
                for l in g.qbs.values():
                    l.plays += int(rng.integers(0, 60))
                    for v in l.targets.values():
                        v[2] = float(rng.integers(0, 900))
        a, _ = Q.walk_forward(g1, 2022, 100)
        b, _ = Q.walk_forward(g2, 2022, 100)

        def pick(rows, f):
            return [r["mean"] for r in rows if f(r["week"])]
        self.assertEqual(pick(a, lambda w: w <= 6), pick(b, lambda w: w <= 6))
        # the test has teeth: poison does reach forecasts made after it happened
        self.assertNotEqual(pick(a, lambda w: w > 6), pick(b, lambda w: w > 6))

    def test_rejects_mixed_weeks_and_bad_lines(self):
        with self.assertRaises(ValueError):
            self.eng.observe([self.games[0], self.games[-1]])
        g = copy.deepcopy(self.games[0])
        next(iter(g.qbs.values())).untargeted += 1
        with self.assertRaises(ValueError):
            g.validate()

    def test_roles(self):
        self.assertEqual(self.eng.role(Q.Pregame(2030, 1, "T1", "T2", "x")), "start")
        s, _ = self.eng.last_start["T1"]
        self.assertEqual(self.eng.role(Q.Pregame(s, 99, "T1", "T2", "someone")), "spot")
        self.assertTrue(self.eng.exit_shares and max(self.eng.exit_shares) < 1)

    def test_qb_change_moves_te_targets(self):
        te = lambda q: self.eng.simulate(Q.Pregame(2023, 13, f"T{q}", "T0", f"T{q}a", f"T{q}b",
                                                   roster(f"T{q}")), 3000)
        # learned TE share must track each team's true history
        sim, real = [], []
        for i in range(12):
            s = te(i)
            sim.append(s["receivers"][f"T{i}TE0"]["targets"].mean()
                       / sum(r["targets"].mean() for r in s["receivers"].values()))
            ls = [g.qbs[f"T{i}a"] for g in self.games if f"T{i}a" in g.qbs]
            real.append(sum(l.targets.get(f"T{i}TE0", [0])[0] for l in ls)
                        / sum(l.rec(0) for l in ls))
        self.assertGreater(np.corrcoef(sim, real)[0, 1], .8)

    def test_qb_swap_changes_receivers(self):
        # evidence that QB "x" feeds TEs must raise TE share when x replaces y
        e = copy.deepcopy(self.eng)
        T = e.rates["target"]
        T.hp["qbpos"] = [8, 1.0, 1.0]
        T.state["qbpos"][("x", "TE")] = (60.0, 30.0, 2023, 12)

        def te(q):
            p = Q.Pregame(2024, 1, "T1", "T2", q, "z", roster("T1"))
            return e.simulate(p, 4000)["receivers"]["T1TE0"]["targets"].mean()
        self.assertGreater(te("x"), te("y") * 1.2)

    def test_diagnosis_sums_to_error(self):
        g = self.games[-1]
        s = self.eng.simulate(g.pre, 500)
        tot = sum(l.plays for l in g.qbs.values())
        for d in Q.diagnose(s["qbs"][g.pre.starter], s["plays"], g.qbs[g.pre.starter], tot):
            self.assertAlmostEqual(sum(d["causes"].values()), d["error"], places=6)

    def test_updating_helps_only_when_skill_changes(self):
        def gain(drift, sd):
            # one 12-team season is too little data to detect a real gain; pool four
            out = []
            for seed in (5, 6, 7, 8):
                rows, _ = Q.walk_forward(league(drift=drift, qb_sd=sd, seed=seed), 2023, 300)
                out += [dict(r, week=(seed, r["week"])) for r in rows
                        if r["stat"] == "pass_yards"]
            return Q.compare(out)
        moving, still = gain(.04, .06), gain(0, 0)
        print("pass_yards % gain vs frozen: drifting", moving, "| identical QBs", still)
        self.assertGreater(moving[1], 0)   # real change: interval above zero
        self.assertLessEqual(still[1], 0)  # nothing to learn: no false claim

    def test_crps_does_not_flatter_small_samples(self):
        rng = np.random.default_rng(0)
        y, oracle = rng.normal(size=2000), rng.normal(size=1000)
        small = np.mean([Q.crps(rng.normal(size=8), v) for v in y])
        self.assertGreater(small, 1.05 * np.mean([Q.crps(oracle, v) for v in y]))

    def test_shared_qb_effect_recovered(self):
        rng, weeks = np.random.default_rng(0), []
        for w in range(1, 151):
            g = rng.gamma(1 / .04, .04, 10)
            weeks.append(((2021, w), [
                (self.eng._ctx(Q.Pregame(2021, w, f"t{q}", "d", f"q{q}"), f"q{q}", "start", (q, r), "WR"),
                 5, rng.normal(50 * g[q], 15)) for q in range(10) for r in range(4)]))
        r = Q.Rate(*Q.SPECS["ypc"])
        r.fit(weeks)
        self.assertAlmostEqual(r.shared, .04, delta=.012)

    def test_crps(self):
        self.assertAlmostEqual(Q.crps([3, 3, 3], 5), 2)
        x = np.random.default_rng(0).normal(size=20000)
        self.assertAlmostEqual(Q.crps(x, 0), .2337, places=2)

    def test_nflverse_loader(self):
        base = dict(game_id="g", posteam="A", defteam="B", season="2024", week="1")
        acts = [
            dict(play_type="pass", pass_attempt="1", passer_player_id="q1",
                 receiver_player_id="w", complete_pass="1", passing_yards="20",
                 pass_touchdown="1"),
            dict(play_type="pass", pass_attempt="1", sack="1", passer_player_id="q1"),
            dict(play_type="run", qb_scramble="1", rush_attempt="1", rusher_player_id="q1",
                 rushing_yards="8"),
            dict(play_type="pass", pass_attempt="1", passer_player_id="w",
                 receiver_player_id="t"),  # trick pass
            dict(play_type="pass", pass_attempt="1", passer_player_id="q2", interception="1",
                 receiver_player_id="NA"),
            dict(play_type="run", rush_attempt="1", rusher_player_id="r", rushing_yards="4"),
            dict(play_type="qb_kneel", rush_attempt="1", rusher_player_id="q2",
                 rushing_yards="-1"),
            dict(play_type="no_play", pass_attempt="1", passer_player_id="q1")]
        cols = ["game_id", "play_id", "posteam", "defteam", "season", "week", "play_type",
                "pass_attempt", "sack", "qb_scramble", "rush_attempt", "complete_pass",
                "interception", "passing_yards", "rushing_yards", "pass_touchdown",
                "rush_touchdown", "two_point_attempt", "passer_player_id",
                "receiver_player_id", "rusher_player_id"]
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
                for i, p in (("q1", "QB"), ("q2", "QB"), ("w", "WR"), ("t", "TE"), ("r", "RB")):
                    w.writerow([2024, 1, "A", i, p, "ACT"])
            (g,) = Q.load_nflverse([f1], [f2], {("g", "A"): "q1"})
        a, b = g.qbs["q1"], g.qbs["q2"]
        self.assertEqual((a.plays, a.dropbacks, a.sacks, a.scrambles, a.attempts), (3, 3, 1, 1, 1))
        self.assertEqual(a.targets, {"w": [1, 1, 20.0, 1]})
        self.assertEqual((b.plays, b.attempts, b.ints, b.untargeted, b.carries), (3, 1, 1, 1, 1))
        self.assertEqual(g.pre.backup, "q2")


if __name__ == "__main__":
    unittest.main()