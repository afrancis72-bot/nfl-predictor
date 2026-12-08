#!/usr/bin/env python3
"""
nfl_engine.py -- decomposed state-space projection engine for NFL skill players.

Structure (rationale in the companion design doc):

      team volume    negative-binomial GLM on market lines
    x opportunity    discounted Beta-Binomial player state: learned forgetting,
                     priors by position x depth slot, pregame role-change resets,
                     availability-weighted redistribution of vacated share
    x efficiency     shrinkage states with learned forgetting + opponent states
    x touchdowns     environment-normalised rates (implied-total elasticity
                     learned from team-level data)
    -> Monte Carlo of raw box-score stats with shared team-volume draws
    -> DraftKings scoring

Every global parameter is estimated on training seasons only, by maximising
one-step-ahead predictive log-likelihood of the raw statistics. Week-to-week
learning is a filter update of player and defence states; its value is measured
by ablation against an identical model whose states are frozen for the season.

INPUT: one row per (player, game) for every RB/WR/TE listed pregame.
  pregame columns  season, week, game_id, team, opp, player_id, position,
                   depth_rank, active_prob, implied_total, spread
  label columns    team_targets, team_carries, targets, receptions, rec_yards,
                   rec_td, carries, rush_yards, rush_td, played
Pregame columns must hold values known at decision time (doc, section 7).
Labels are read only for weeks strictly before the forecast week, and for
scoring. `future_poison_test` checks this mechanically.

Run `python nfl_engine.py` for an end-to-end demonstration on a synthetic
league. Synthetic results show the machinery works; they say nothing about
real-world predictive advantage.

Dependencies: numpy, pandas, scipy.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

POSITIONS = ("RB", "WR", "TE")
POS_IDX = {p: i for i, p in enumerate(POSITIONS)}
MAX_DEPTH = 3
PREGAME = ["season", "week", "game_id", "team", "opp", "player_id", "position",
           "depth_rank", "active_prob", "implied_total", "spread"]
LABELS = ["team_targets", "team_carries", "targets", "receptions", "rec_yards",
          "rec_td", "carries", "rush_yards", "rush_td", "played"]
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
STATE_COLS = ["a_t", "b_t", "a_c", "b_c", "cr_a", "cr_b", "ypr", "ypc",
              "tdr_a", "tdr_b", "tdc_a", "tdc_b", "env"]


# --------------------------------------------------------------------------- #
# Scoring and likelihood helpers
# --------------------------------------------------------------------------- #
def dk_points(rec, rec_yds, rec_td, rush_yds, rush_td):
    """DraftKings skill-position scoring (fumbles and 2-pt conversions omitted)."""
    rec_yds = np.asarray(rec_yds, float)
    rush_yds = np.asarray(rush_yds, float)
    return (np.asarray(rec, float) + 0.1 * rec_yds + 6 * np.asarray(rec_td, float)
            + 0.1 * rush_yds + 6 * np.asarray(rush_td, float)
            + 3.0 * (rec_yds >= 100) + 3.0 * (rush_yds >= 100))


def bb_logpmf(k, n, a, b):
    """Beta-binomial log pmf, vectorised."""
    return (special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
            + special.betaln(k + a, n - k + b) - special.betaln(a, b))


def crps_samples(x, y):
    """Sample CRPS per row: E|X-y| - 0.5 E|X-X'| (exact for the empirical distribution)."""
    x = np.sort(x, axis=1)
    n = x.shape[1]
    w = (2 * np.arange(1, n + 1) - n - 1) / n ** 2
    return np.abs(x - y[:, None]).mean(1) - (x * w).sum(1)


# --------------------------------------------------------------------------- #
# Learned global parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    lam: float = 0.85        # per-game retention of share evidence
    kappa: float = 40.0      # share prior strength (team opportunities)
    rho: float = 0.4         # share evidence kept after a pregame depth-chart change
    tau: float = 0.8         # fraction of vacated share absorbed by listed teammates
    lam_off: float = 0.5     # evidence kept across an offseason
    lam_e: float = 0.97      # per-game retention of efficiency / opponent evidence
    kappa_e: float = 30.0    # efficiency prior strength (receptions / carries)
    kappa_td: float = 150.0  # TD-rate prior strength (opportunities)
    kappa_d: float = 300.0   # opponent prior strength (yards)

    UNIT = ("lam", "rho", "tau", "lam_off", "lam_e")   # (0,1) parameters, logit scale

    def to_vec(self):
        return np.array([special.logit(getattr(self, f.name)) if f.name in self.UNIT
                         else np.log(getattr(self, f.name)) for f in fields(self)])

    @classmethod
    def from_vec(cls, v):
        names = [f.name for f in fields(cls)]
        return cls(**{n: float(special.expit(x)) if n in cls.UNIT else float(np.exp(np.clip(x, -5, 9)))
                      for n, x in zip(names, v)})


class Priors:
    """Empirical-Bayes prior means and dispersions, estimated from training seasons only."""

    def fit(self, df: pd.DataFrame) -> "Priors":
        d = df[df.played > 0]
        pos = d.position.map(POS_IDX).to_numpy()
        dep = np.clip(d.depth_rank.fillna(MAX_DEPTH).to_numpy(), 1, MAX_DEPTH).astype(int) - 1
        tg, tt = d.targets.to_numpy(float), d.team_targets.to_numpy(float)
        ca, tc = d.carries.to_numpy(float), d.team_carries.to_numpy(float)
        self.share_t = np.full((3, MAX_DEPTH), 0.02)
        self.share_c = np.full((3, MAX_DEPTH), 0.01)
        for i in range(3):
            for j in range(MAX_DEPTH):
                m = (pos == i) & (dep == j)
                if m.sum() >= 20:
                    self.share_t[i, j] = tg[m].sum() / tt[m].sum()
                    self.share_c[i, j] = ca[m].sum() / tc[m].sum()
        self.share_t = np.clip(self.share_t, 0.003, 0.5)
        self.share_c = np.clip(self.share_c, 0.002, 0.7)

        def by_pos(x):
            return np.bincount(pos, weights=np.asarray(x, float), minlength=3)

        rec, ryd, uyd = d.receptions.to_numpy(float), d.rec_yards.to_numpy(float), d.rush_yards.to_numpy(float)
        self.cr = np.clip(by_pos(rec) / np.maximum(by_pos(tg), 1), 0.3, 0.9)
        self.ypr = np.clip(by_pos(ryd) / np.maximum(by_pos(rec), 1), 4, 20)
        self.ypc = np.clip(by_pos(uyd) / np.maximum(by_pos(ca), 1), 2, 8)
        # per-opportunity dispersion of yards (includes between-player spread: conservative)
        self.sd_rec, self.sd_rush = np.full(3, 8.0), np.full(3, 5.0)
        for i in range(3):
            m = (pos == i) & (rec > 0)
            if m.sum() > 30:
                self.sd_rec[i] = np.sqrt(np.sum((ryd[m] - rec[m] * self.ypr[i]) ** 2) / rec[m].sum())
            m = (pos == i) & (ca > 0)
            if m.sum() > 30:
                self.sd_rush[i] = np.sqrt(np.sum((uyd[m] - ca[m] * self.ypc[i]) ** 2) / ca[m].sum())
        self.k_rec = (self.ypr / self.sd_rec) ** 2          # gamma shape per reception

        # TD elasticity to implied team total, learned at team-game level (Poisson GLM)
        g = df.groupby(["game_id", "team"]).agg(imp=("implied_total", "first"),
                                                tt=("team_targets", "first"), tc=("team_carries", "first"),
                                                td1=("rec_td", "sum"), td2=("rush_td", "sum"))
        self.imp_ref = float(g.imp.mean())
        x = np.log(g.imp.to_numpy(float) / self.imp_ref)
        n = (g.tt + g.tc).to_numpy(float)
        y = (g.td1 + g.td2).to_numpy(float)

        def nll(b):
            mu = n * np.exp(b[0] + b[1] * x)
            return np.sum(mu - y * np.log(mu + 1e-12))

        self.td_elast = float(optimize.minimize(nll, [np.log(y.sum() / n.sum()), 1.0]).x[1])
        env = (d.implied_total.to_numpy(float) / self.imp_ref) ** self.td_elast
        self.tdr = np.clip(by_pos(d.rec_td) / np.maximum(by_pos(rec * env), 1), 0.001, 0.5)
        self.tdc = np.clip(by_pos(d.rush_td) / np.maximum(by_pos(ca * env), 1), 0.005, 0.2)
        return self


class TeamVolume:
    """Negative-binomial GLM for team targets and carries given market lines."""

    @staticmethod
    def _X(implied, spread):
        implied, spread = np.asarray(implied, float), np.asarray(spread, float)
        return np.column_stack([np.ones_like(implied), (implied - 22.5) / 4.0, spread / 6.0])

    @staticmethod
    def _fit(X, y):
        def nll(b):
            eta = X @ b
            return np.sum(np.exp(eta) - y * eta)
        b = optimize.minimize(nll, np.r_[np.log(y.mean()), 0.0, 0.0], method="BFGS").x
        mu = np.exp(X @ b)
        excess = np.mean((y - mu) ** 2) - np.mean(mu)
        r = np.mean(mu ** 2) / excess if excess > 0 else 1e4
        return b, float(np.clip(r, 2, 1e4))

    def fit(self, df):
        g = df.groupby(["game_id", "team"]).agg(imp=("implied_total", "first"), spr=("spread", "first"),
                                                tt=("team_targets", "first"), tc=("team_carries", "first"))
        X = self._X(g.imp, g.spr)
        self.b_p, self.r_p = self._fit(X, g.tt.to_numpy(float))
        self.b_r, self.r_r = self._fit(X, g.tc.to_numpy(float))
        return self

    def predict(self, implied, spread):
        X = self._X(implied, spread)
        return np.exp(X @ self.b_p), np.exp(X @ self.b_r)


# --------------------------------------------------------------------------- #
# State filter
# --------------------------------------------------------------------------- #
def prepare(df: pd.DataFrame) -> dict:
    """Sort chronologically and convert to arrays with week boundaries."""
    df = df.sort_values(["season", "week", "game_id", "team", "player_id"]).reset_index(drop=True)
    teams = pd.Index(sorted(set(df.team) | set(df.opp)))
    A = {"df": df, "n_teams": len(teams)}
    A["pid"] = pd.factorize(df.player_id)[0]
    A["team"], A["opp"] = teams.get_indexer(df.team), teams.get_indexer(df.opp)
    A["pos"] = df.position.map(POS_IDX).to_numpy()
    if np.isnan(A["pos"].astype(float)).any():
        raise ValueError("positions must be RB, WR or TE")
    A["pos"] = A["pos"].astype(int)
    A["dep"] = np.clip(df.depth_rank.fillna(MAX_DEPTH).to_numpy(), 1, MAX_DEPTH).astype(int) - 1
    A["tg"] = pd.factorize(df.game_id.astype(str) + "|" + df.team.astype(str))[0]
    A["season"], A["week"] = df.season.to_numpy(), df.week.to_numpy()
    for c in ["active_prob", "implied_total", "spread"] + LABELS:
        A[c] = df[c].to_numpy(float)
    key = A["season"] * 100 + A["week"]
    cuts = np.flatnonzero(np.diff(key)) + 1
    A["weeks"] = list(zip(np.r_[0, cuts], np.r_[cuts, len(df)]))
    return A


def _redistribute(a, b, pact, inv, tau):
    """Move expected share of players unlikely to play onto listed teammates."""
    conc = a + b
    s = a / conc
    vac = np.bincount(inv, (1 - pact) * s)
    kept = np.bincount(inv, pact * s)
    s2 = np.clip(s * (1 + tau * vac[inv] / np.maximum(kept[inv], 1e-9)), 1e-4, 0.95)
    return s2 * conc, (1 - s2) * conc


def run_filter(A, pri: Priors, p: Params, collect=(), freeze=(), loglik=True, stop_after=None):
    """
    Walk forward week by week. For each week: form pregame posteriors from
    evidence through the previous week (+ pregame info), optionally record them,
    score the realised week (log-likelihood), then absorb it into the states.
    `freeze`: seasons in which states are not updated (ablation).
    Returns (log-likelihood, DataFrame of pregame states for `collect` seasons).
    """
    n_p, n_t = A["pid"].max() + 1, A["n_teams"]
    E = {k: np.zeros(n_p) for k in ("tk", "tn", "ck", "cn", "rec", "tgt", "ryd", "rrec",
                                     "uyd", "car", "rtd", "rtn", "utd", "utn")}
    D = {k: np.zeros((n_t, 3)) for k in ("ry", "rx", "uy", "ux")}
    last_dep = np.full(n_p, -1)
    last_team = np.full(n_p, -1)
    ll, chunks, season_now = 0.0, [], None

    for lo, hi in A["weeks"]:
        s, w = A["season"][lo], A["week"][lo]
        if season_now is not None and s != season_now:          # offseason discount
            for v in E.values():
                v *= p.lam_off
            for v in D.values():
                v *= p.lam_off
        season_now = s
        sl = slice(lo, hi)
        idx, pos, dep, opp = A["pid"][sl], A["pos"][sl], A["dep"][sl], A["opp"][sl]
        pact = A["active_prob"][sl]

        # pregame changepoint: published depth slot moved -> discount share evidence
        chg = idx[(last_dep[idx] >= 0) & (last_dep[idx] != dep)]
        for k in ("tk", "tn", "ck", "cn"):
            E[k][chg] *= p.rho
        moved = idx[(last_team[idx] >= 0) & (last_team[idx] != A["team"][sl])]
        for k in ("tk","tn","ck","cn"):
            E[k][moved] = 0
        last_team[idx] = A["team"][sl]
        last_dep[idx] = dep

        # opportunity posteriors
        mt, mc = pri.share_t[pos, dep], pri.share_c[pos, dep]
        a_t = mt * p.kappa + E["tk"][idx]
        b_t = (1 - mt) * p.kappa + E["tn"][idx] - E["tk"][idx]
        a_c = mc * p.kappa + E["ck"][idx]
        b_c = (1 - mc) * p.kappa + E["cn"][idx] - E["ck"][idx]
        inv = np.unique(A["tg"][sl], return_inverse=True)[1]
        a_t, b_t = _redistribute(a_t, b_t, pact, inv, p.tau)
        a_c, b_c = _redistribute(a_c, b_c, pact, inv, p.tau)

        # efficiency and opponent posteriors
        ke, kt = p.kappa_e, p.kappa_td
        cr_a = pri.cr[pos] * ke + E["rec"][idx]
        cr_b = np.maximum((1 - pri.cr[pos]) * ke + E["tgt"][idx] - E["rec"][idx], 1e-3)
        ypr0 = (pri.ypr[pos] * ke + E["ryd"][idx]) / (ke + E["rrec"][idx])
        ypc0 = (pri.ypc[pos] * ke + E["uyd"][idx]) / (ke + E["car"][idx])
        mult_r = (p.kappa_d + D["ry"][opp, pos]) / (p.kappa_d + D["rx"][opp, pos])
        mult_u = np.clip((p.kappa_d + D["uy"][opp, pos]) / (p.kappa_d + D["ux"][opp, pos]), 0.3, 3)
        ypr, ypc = ypr0 * mult_r, ypc0 * mult_u
        tdr_a = pri.tdr[pos] * kt + E["rtd"][idx]
        tdr_b = np.maximum((1 - pri.tdr[pos]) * kt + E["rtn"][idx] - E["rtd"][idx], 1e-3)
        tdc_a = pri.tdc[pos] * kt + E["utd"][idx]
        tdc_b = np.maximum((1 - pri.tdc[pos]) * kt + E["utn"][idx] - E["utd"][idx], 1e-3)
        env = (A["implied_total"][sl] / pri.imp_ref) ** pri.td_elast

        if s in collect:
            st = A["df"].iloc[lo:hi].copy()
            for name, val in zip(STATE_COLS, (a_t, b_t, a_c, b_c, cr_a, cr_b, ypr, ypc,
                                              tdr_a, tdr_b, tdc_a, tdc_b, env)):
                st[name] = val
            st["tg"] = A["tg"][sl]
            chunks.append(st)
        if stop_after is not None and (s, w) == tuple(stop_after):
            break

        # ---- below this line the week's labels are used (it is now "completed")
        pl = A["played"][sl] > 0
        if not pl.any():
            continue
        T, C = A["team_targets"][sl][pl], A["team_carries"][sl][pl]
        tg_, rec, ryd, rtd = (A[c][sl][pl] for c in ("targets", "receptions", "rec_yards", "rec_td"))
        car, uyd, utd = (A[c][sl][pl] for c in ("carries", "rush_yards", "rush_td"))
        q, envp = pos[pl], env[pl]

        if loglik:
            ll += bb_logpmf(tg_, T, a_t[pl], b_t[pl]).sum()
            ll += bb_logpmf(car, C, a_c[pl], b_c[pl]).sum()
            ll += bb_logpmf(rec, tg_, cr_a[pl], cr_b[pl]).sum()
            m = rec > 0
            ll += stats.norm.logpdf(ryd[m], rec[m] * ypr[pl][m], np.sqrt(rec[m]) * pri.sd_rec[q[m]]).sum()
            m = car > 0
            ll += stats.norm.logpdf(uyd[m], car[m] * ypc[pl][m], np.sqrt(car[m]) * pri.sd_rush[q[m]]).sum()
            for k_, n_, a_, b_ in ((rtd, rec, tdr_a[pl], tdr_b[pl]), (utd, car, tdc_a[pl], tdc_b[pl])):
                conc = a_ + b_
                mtd = np.clip(a_ / conc * envp, 1e-5, 0.5)
                ll += bb_logpmf(k_, n_, mtd * conc, (1 - mtd) * conc).sum()

        if s in freeze:
            continue
        i = idx[pl]
        for k, x in (("tk", tg_), ("tn", T), ("ck", car), ("cn", C)):
            E[k][i] = p.lam * E[k][i] + x
        for k, x in (("rec", rec), ("tgt", tg_), ("ryd", ryd), ("rrec", rec), ("uyd", uyd), ("car", car),
                     ("rtd", rtd / envp), ("rtn", rec), ("utd", utd / envp), ("utn", car)):
            E[k][i] = p.lam_e * E[k][i] + x
        o = opp[pl]                         # opponent: realised vs expected yards given realised volume
        uo = np.unique(o)
        for v in D.values():
            v[uo] *= p.lam_e
        np.add.at(D["ry"], (o, q), ryd)
        np.add.at(D["rx"], (o, q), rec * ypr0[pl])
        np.add.at(D["uy"], (o, q), uyd)
        np.add.at(D["ux"], (o, q), car * ypc0[pl])

    states = pd.concat(chunks, ignore_index=True) if chunks else None
    return ll, states


def fit_params(A, pri, init: Params | None = None, maxiter=300):
    """Maximise one-step-ahead predictive log-likelihood over training seasons."""
    def f(x):
        v = run_filter(A, pri, Params.from_vec(x))[0]
        return -v if np.isfinite(v) else 1e12
    res = optimize.minimize(f, (init or Params()).to_vec(), method="Nelder-Mead",
                            options={"maxiter": maxiter, "xatol": 1e-2, "fatol": 0.5})
    if not np.isfinite(res.fun) or res.fun >= 1e12:
        raise ValueError("Invalid fitted likelihood")
    if not res.success:
        print("WARNING: parameter optimizer did not converge:", res.message)
    return Params.from_vec(res.x), -res.fun


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def allocate_team_opportunity(N, share, active, inv, rng):
    """Conserved categorical allocations with explicit untracked-player remainder."""
    out = np.zeros_like(N, dtype=int)
    for k in np.unique(inv):
        ids = np.flatnonzero(inv == k)
        raw = np.maximum(share[ids], 0) * active[ids]
        # Preserve unallocated share, normalize excess; no opportunity creation.
        probs = raw / np.maximum(raw.sum(axis=0), 1)
        remaining = N[ids[0]].copy()
        mass = np.ones_like(remaining, dtype=float)
        for j, i in enumerate(ids):
            q = np.divide(probs[j], mass, out=np.zeros_like(mass), where=mass>1e-12)
            out[i] = rng.binomial(remaining, np.clip(q,0,1))
            remaining -= out[i]
            mass = np.maximum(mass-probs[j],0)
        assert np.all(out[ids].sum(axis=0) <= N[ids[0]])
    return out

def simulate(states, vol: TeamVolume, pri: Priors, n_sims=2000, seed=0):
    """Joint Monte Carlo of box-score stats; team volume shared by teammates."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in states.groupby(["season", "week"], sort=True):
        g = g[g.active_prob > 0]
        n, S = len(g), n_sims
        col = {c: g[c].to_numpy(float)[:, None] for c in STATE_COLS + ["active_prob"]}
        pos = g.position.map(POS_IDX).to_numpy().astype(int)
        mu_p, mu_r = vol.predict(g.implied_total, g.spread)
        _, first, inv = np.unique(g.tg.to_numpy(), return_index=True, return_inverse=True)
        Np = rng.negative_binomial(vol.r_p, (vol.r_p / (vol.r_p + mu_p[first]))[:, None],
                                   size=(len(first), S))[inv]
        Nr = rng.negative_binomial(vol.r_r, (vol.r_r / (vol.r_r + mu_r[first]))[:, None],
                                   size=(len(first), S))[inv]
        act = rng.random((n, S)) < col["active_prob"]
        tg = allocate_team_opportunity(Np, rng.beta(col["a_t"], col["b_t"], size=(n,S)), act, inv, rng)
        rec = rng.binomial(tg, rng.beta(col["cr_a"], col["cr_b"], size=(n, S)))
        k = pri.k_rec[pos][:, None]
        ryd = np.where(rec > 0, np.rint(rng.normal(rec * col["ypr"], np.sqrt(rec)*pri.sd_rec[pos][:,None])), 0.0)
        rtd = rng.binomial(rec, np.clip(rng.beta(col["tdr_a"], col["tdr_b"], size=(n, S)) * col["env"], 0, 0.9))
        car = allocate_team_opportunity(Nr, rng.beta(col["a_c"], col["b_c"], size=(n,S)), act, inv, rng)
        uyd = np.rint(rng.normal(car * col["ypc"], np.sqrt(car) * pri.sd_rush[pos][:, None]))
        utd = rng.binomial(car, np.clip(rng.beta(col["tdc_a"], col["tdc_b"], size=(n, S)) * col["env"], 0, 0.9))
        assert np.all(rtd <= rec) and np.all(rec <= tg) and np.all(utd <= car)
        pts = dk_points(rec, ryd, rtd, uyd, utd) * act

        played = g.played.to_numpy() > 0
        y = np.where(g.played.isna(), np.nan, np.where(played, dk_points(g.receptions, g.rec_yards, g.rec_td, g.rush_yards, g.rush_td), 0.0))
        res = g[PREGAME + LABELS].copy()
        res["actual"], res["mean"], res["sd"] = y, pts.mean(1), pts.std(1)
        for qv, row in zip(QUANTILES, np.quantile(pts, QUANTILES, axis=1)):
            res[f"q{int(qv * 100)}"] = row
        res["crps"] = crps_samples(pts, y)
        res["pit"] = np.where(np.isfinite(y), (pts < y[:, None]).mean(1) + rng.random(n) * (pts == y[:, None]).mean(1), np.nan)
        res["proj_targets"], res["proj_carries"] = (tg * act).mean(1), (car * act).mean(1)
        # component expectations conditional on playing (for error attribution)
        a = {c: col[c][:, 0] for c in col}
        res["v_p"], res["v_r"] = mu_p, mu_r
        res["s_t"], res["s_c"] = a["a_t"] / (a["a_t"] + a["b_t"]), a["a_c"] / (a["a_c"] + a["b_c"])
        res["e_cr"], res["e_ypr"], res["e_ypc"] = a["cr_a"] / (a["cr_a"] + a["cr_b"]), a["ypr"], a["ypc"]
        res["t_r"] = a["tdr_a"] / (a["tdr_a"] + a["tdr_b"]) * a["env"]
        res["t_c"] = a["tdc_a"] / (a["tdc_a"] + a["tdc_b"]) * a["env"]
        out.append(res)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- #
# Baseline, walk-forward backtest, evaluation
# --------------------------------------------------------------------------- #
def trailing_baseline(df, season, window=8):
    """Trailing mean of a player's last `window` games, falling back to a position x depth pool."""
    d = df[df.season <= season].sort_values(["season", "week"]).copy()
    pts = dk_points(d.receptions, d.rec_yards, d.rec_td, d.rush_yards, d.rush_td)
    d["pts"] = np.where(d.played > 0, pts, np.nan)
    d["trail"] = d.groupby("player_id")["pts"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    hist = d[(d.season < season) & (d.played > 0)]
    pool = hist.groupby(["position", "depth_rank"])["pts"].mean().rename("pool").reset_index()
    d = d.merge(pool, on=["position", "depth_rank"], how="left")
    d["baseline"] = d.trail.fillna(d.pool).fillna(hist.pts.mean()) * d.active_prob
    return d.loc[d.season == season, ["season", "week", "player_id", "baseline"]]


def walk_forward(df, test_seasons, n_sims=2000, maxiter=300, seed=0, verbose=True):
    """Rolling-origin backtest: for each test season, fit on earlier seasons only,
    then forecast every week before absorbing it. Also runs a frozen-state ablation."""
    preds, fitted = [], {}
    for s in test_seasons:
        train = df[df.season < s]
        pri, vol = Priors().fit(train), TeamVolume().fit(train)
        params, ll = fit_params(prepare(train), pri, maxiter=maxiter)
        A = prepare(df[df.season <= s])
        live = simulate(run_filter(A, pri, params, collect={s}, loglik=False)[1], vol, pri, n_sims, seed)
        frozen = simulate(run_filter(A, pri, params, collect={s}, freeze={s}, loglik=False)[1],
                          vol, pri, n_sims, seed)
        assert (live.player_id.to_numpy() == frozen.player_id.to_numpy()).all()
        live["crps_frozen"], live["mean_frozen"] = frozen.crps.to_numpy(), frozen["mean"].to_numpy()
        live = live.merge(trailing_baseline(df, s), on=["season", "week", "player_id"], how="left")
        live["ae_model"] = (live.actual - live["mean"]).abs()
        live["ae_frozen"] = (live.actual - live.mean_frozen).abs()
        live["ae_baseline"] = (live.actual - live.baseline).abs()
        preds.append(live)
        fitted[s] = dict(params=params, priors=pri, volume=vol, train_loglik=ll)
        if verbose:
            print(f"season {s}: fitted {params}")
    return pd.concat(preds, ignore_index=True), fitted


def block_bootstrap_diff(df, a, b, n_boot=4000, seed=0):
    """Mean of (a - b) with a 95% interval from resampling whole weeks.
    For losses, negative = `a` better. p = share of bootstrap means >= 0."""
    wk = (df[a] - df[b]).groupby([df.season, df.week]).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(wk), size=(n_boot, len(wk)))
    boots = wk["sum"].to_numpy()[i].sum(1) / wk["count"].to_numpy()[i].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=wk["sum"].sum() / wk["count"].sum(), lo=lo, hi=hi, p=float((boots >= 0).mean()))


def calibration(pred):
    cov = ((pred.actual >= pred.q10) & (pred.actual <= pred.q90)).mean()
    dec = np.histogram(pred.pit, bins=10, range=(0, 1))[0] / len(pred)
    return dict(coverage_80=float(cov), pit_deciles=np.round(dec, 3))


def learning_curve(pred):
    return (pred.groupby("week").agg(live=("crps", "mean"), frozen=("crps_frozen", "mean"))
            .assign(gain=lambda t: t.frozen - t.live))


def rank_skill(pred, a="mean", b="baseline", min_n=5):
    """Within position-week Spearman correlation with outcomes, model vs comparator."""
    rows = []
    for (s, w, p), g in pred[pred.active_prob > 0].groupby(["season", "week", "position"]):
        if len(g) >= min_n:
            rows.append(dict(season=s, week=w, position=p,
                             r_model=stats.spearmanr(g[a], g.actual)[0],
                             r_comp=stats.spearmanr(g[b], g.actual)[0]))
    return pd.DataFrame(rows).dropna()


# --------------------------------------------------------------------------- #
# Error diagnosis
# --------------------------------------------------------------------------- #
GROUPS = {"volume": ("v_p", "v_r"), "share": ("s_t", "s_c"),
          "efficiency": ("e_cr", "e_ypr", "e_ypc"), "touchdowns": ("t_r", "t_c")}


def _pts_expect(v_p, v_r, s_t, s_c, e_cr, e_ypr, e_ypc, t_r, t_c):
    tg, car = v_p * s_t, v_r * s_c
    rec = tg * e_cr
    return rec + 0.1 * (rec * e_ypr + car * e_ypc) + 6 * (rec * t_r + car * t_c)


def component_attribution(pred):
    """Exact Shapley split of |expected - actual| (bonus-free points) into
    volume / share / efficiency / touchdown errors, per player-game."""
    d = pred[pred.played > 0].copy()
    tg, car, rec = (d[c].to_numpy(float) for c in ("targets", "carries", "receptions"))
    tt, tc = np.maximum(d.team_targets.to_numpy(float), 1), np.maximum(d.team_carries.to_numpy(float), 1)
    act = {"v_p": tt, "v_r": tc, "s_t": tg / tt, "s_c": car / tc,
           "e_cr": np.where(tg > 0, rec / np.maximum(tg, 1), d.e_cr),
           "e_ypr": np.where(rec > 0, d.rec_yards / np.maximum(rec, 1), d.e_ypr),
           "e_ypc": np.where(car > 0, d.rush_yards / np.maximum(car, 1), d.e_ypc),
           "t_r": np.where(rec > 0, d.rec_td / np.maximum(rec, 1), d.t_r),
           "t_c": np.where(car > 0, d.rush_td / np.maximum(car, 1), d.t_c)}
    y0 = rec + 0.1 * (d.rec_yards + d.rush_yards).to_numpy(float) + 6 * (d.rec_td + d.rush_td).to_numpy(float)
    names = list(GROUPS)
    cache = {}

    def err(subset):
        if subset not in cache:
            known = {c for gname in subset for c in GROUPS[gname]}
            args = {c: (act[c] if c in known else d[c].to_numpy(float)) for c in act}
            cache[subset] = np.abs(_pts_expect(**args) - y0)
        return cache[subset]

    n = len(names)
    for gname in names:
        others = [x for x in names if x != gname]
        val = np.zeros(len(d))
        for r in range(n):
            for S in combinations(others, r):
                wgt = factorial(r) * factorial(n - r - 1) / factorial(n)
                val += wgt * (err(tuple(sorted(S))) - err(tuple(sorted(S + (gname,)))))
        d[f"attr_{gname}"] = val
    d["err_struct"] = err(())
    return d


def slice_report(attr, by, n_boot=2000, seed=0, alpha=0.10, min_weeks=5):
    """Excess attributed error by slice vs the overall mean, week-block bootstrap,
    Benjamini-Hochberg q-values. Only flagged slices should generate hypotheses."""
    cols = [f"attr_{g}" for g in GROUPS]
    overall = attr[cols].sum(axis=1).mean()
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in attr.groupby(by):
        ex = g[cols].sum(axis=1) - overall
        wk = ex.groupby([g.season, g.week]).agg(["sum", "count"])
        if len(wk) < min_weeks:
            continue
        i = rng.integers(0, len(wk), size=(n_boot, len(wk)))
        boots = wk["sum"].to_numpy()[i].sum(1) / wk["count"].to_numpy()[i].sum(1)
        p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
        rows.append({by: key, "n": len(g), "excess_error": ex.mean(),
                     **{c: g[c].mean() for c in cols}, "p": p})
    rep = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(rep)
    rep["q"] = np.minimum.accumulate((rep.p.to_numpy() * m / np.arange(1, m + 1))[::-1])[::-1].clip(max=1)
    rep["flag"] = rep.q < alpha
    return rep


def residual_signal_test(pred, col="mean", n_perm=500, seed=0):
    """Lag-1 autocorrelation of each player's residuals vs a within-player permutation null.
    If this does not reject, a residual-correction layer can only add noise."""
    d = pred[pred.played > 0].sort_values(["player_id", "season", "week"])
    r = (d.actual - d[col]).to_numpy()
    pid = d.player_id.to_numpy()
    same = pid[1:] == pid[:-1]
    obs = np.corrcoef(r[1:][same], r[:-1][same])[0, 1]
    codes = pd.factorize(pid)[0]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        rp = r[np.lexsort((rng.random(len(r)), codes))]
        null.append(np.corrcoef(rp[1:][same], rp[:-1][same])[0, 1])
    return dict(lag1_corr=float(obs), p_value=float((np.abs(null) >= abs(obs)).mean()))


def future_poison_test(df, season, week, pri, params, seed=0):
    """Replace every label at or after (season, week) with noise; pregame states for
    that week must be bit-identical. Run this for every feature you add."""
    d = df[df.season <= season]
    target = ((d.season == season) & (d.week >= week)).to_numpy()
    bad = d.copy()
    rng = np.random.default_rng(seed)
    for c in LABELS:
        bad.loc[target, c] = rng.integers(0, 60, target.sum())
    s1 = run_filter(prepare(d), pri, params, collect={season}, loglik=False, stop_after=(season, week))[1]
    s2 = run_filter(prepare(bad), pri, params, collect={season}, loglik=False, stop_after=(season, week))[1]
    s1, s2 = s1[s1.week == week], s2[s2.week == week]
    return bool(np.array_equal(s1[STATE_COLS].to_numpy(float), s2[STATE_COLS].to_numpy(float)))


# --------------------------------------------------------------------------- #
# Synthetic league (for testing the machinery only)
# --------------------------------------------------------------------------- #
def make_synthetic(seasons=range(2018, 2024), n_teams=16, seed=7):
    """Persistent roles, weekly drift, UNANNOUNCED breakouts and busts, injuries,
    depth charts that lag true roles by a week, and opponent effects."""
    rng = np.random.default_rng(seed)
    slots = [("WR", 1.0, 0.03), ("WR", 0.75, 0.02), ("WR", 0.45, 0.0), ("TE", 0.6, 0.0),
             ("TE", 0.2, 0.0), ("RB", 0.35, 1.0), ("RB", 0.15, 0.5)]
    base = {"WR": (0.63, 12.5, 6.0, 0.045), "TE": (0.70, 10.5, 4.0, 0.055), "RB": (0.78, 7.5, 4.3, 0.03)}
    counter = [0]

    def new_player(pos, tw, cw):
        counter[0] += 1
        cr, ypr, ypc, td = base[pos]
        return dict(player_id=f"P{counter[0]:05d}", position=pos,
                    tw=tw * rng.lognormal(0, 0.25), cw=cw * rng.lognormal(0, 0.25),
                    cr=float(np.clip(cr + rng.normal(0, 0.05), 0.4, 0.9)),
                    ypr=ypr * rng.lognormal(0, 0.12), ypc=ypc * rng.lognormal(0, 0.08), td=td)

    teams = [f"T{i:02d}" for i in range(n_teams)]
    roster = {t: [new_player(*s) for s in slots] for t in teams}
    rows = []
    for season in seasons:
        dfac = {t: (rng.normal(1, 0.08), rng.normal(1, 0.08)) for t in teams}
        for t in teams:
            roster[t] = [new_player(*s) if rng.random() < 0.15 else pl for pl, s in zip(roster[t], slots)]
        for week in range(1, 18):
            order = rng.permutation(teams)
            for gi in range(n_teams // 2):
                home, away = order[2 * gi], order[2 * gi + 1]
                total, spread = rng.normal(45, 4), rng.normal(0, 5.5)
                gid = f"{season}_{week:02d}_{home}_{away}"
                for team, opp, sp in ((home, away, spread), (away, home, -spread)):
                    pls = roster[team]
                    implied = total / 2 - sp / 2
                    for pos in POSITIONS:          # depth chart published from LAST week's roles
                        grp = sorted([p_ for p_ in pls if p_["position"] == pos], key=lambda z: -z["tw"])
                        for r_, p_ in enumerate(grp):
                            p_["depth"] = r_ + 1
                    for p_ in pls:                 # this week's latent changes, not announced
                        p_["tw"] *= np.exp(rng.normal(0, 0.05))
                        p_["cw"] *= np.exp(rng.normal(0, 0.05))
                        u = rng.random()
                        if u < 0.015:
                            p_["tw"] *= 1.8; p_["cw"] *= 1.5
                        elif u < 0.03:
                            p_["tw"] *= 0.55; p_["cw"] *= 0.6
                    active = rng.random(len(pls)) > 0.07
                    tw = np.array([p_["tw"] for p_ in pls]) * active
                    cw = np.array([p_["cw"] for p_ in pls]) * active
                    st = 0.93 * tw / max(tw.sum(), 1e-9)
                    sc = 0.97 * cw / max(cw.sum(), 1e-9)
                    mp = 35 + 0.3 * (implied - 22.5) + 0.35 * sp
                    mr = 26 + 0.35 * (implied - 22.5) - 0.4 * sp
                    T = rng.negative_binomial(40, 40 / (40 + mp))
                    C = rng.negative_binomial(40, 40 / (40 + mr))
                    dp, dr = dfac[opp]
                    env = implied / 22.5
                    for p_, a_, s_t, s_c in zip(pls, active, st, sc):
                        tgt = rec = ryd = rtd = car = uyd = utd = 0
                        if a_:
                            tgt = rng.binomial(T, s_t)
                            rec = rng.binomial(tgt, p_["cr"])
                            ryd = int(round(rng.gamma(1.3 * rec, p_["ypr"] * dp / 1.3))) if rec else 0
                            rtd = rng.binomial(rec, min(p_["td"] * env, 0.5))
                            car = rng.binomial(C, s_c)
                            uyd = int(round(rng.normal(car * p_["ypc"] * dr, np.sqrt(car) * 5.5))) if car else 0
                            utd = rng.binomial(car, min(0.03 * env ** 1.2, 0.5))
                        rows.append(dict(season=season, week=week, game_id=gid, team=team, opp=opp,
                                         player_id=p_["player_id"], position=p_["position"],
                                         depth_rank=p_["depth"], active_prob=float(a_),
                                         implied_total=implied, spread=sp, team_targets=T, team_carries=C,
                                         targets=tgt, receptions=rec, rec_yards=ryd, rec_td=rtd,
                                         carries=car, rush_yards=uyd, rush_td=utd, played=int(a_)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def summarize(pred):
    ev = pred[(pred.active_prob > 0) & pred.actual.notna()]
    print(f"\nscored player-games: {len(ev)}")

    def show(name, r, unit="lower is better for the model"):
        print(f"  {name:<44} diff {r['diff']:+.3f}  95% CI [{r['lo']:+.3f}, {r['hi']:+.3f}]  ({unit})")

    print("Continuous learning (live states vs frozen at season start):")
    show("CRPS live - frozen", block_bootstrap_diff(ev, "crps", "crps_frozen"))
    show("MAE  live - frozen", block_bootstrap_diff(ev, "ae_model", "ae_frozen"))
    print("Versus trailing 8-game average:")
    show("MAE  model - baseline", block_bootstrap_diff(ev, "ae_model", "ae_baseline"))
    rk = rank_skill(ev)
    show("Spearman baseline - model (pos-week)", block_bootstrap_diff(rk, "r_comp", "r_model"))
    cal = calibration(ev)
    print(f"Calibration: 80% interval coverage {cal['coverage_80']:.3f}; PIT deciles {cal['pit_deciles']}")
    lc = learning_curve(ev)
    print(f"Learning curve: mean CRPS gain weeks 1-5 {lc.gain.loc[1:5].mean():+.3f}, "
          f"weeks 10-17 {lc.gain.loc[10:].mean():+.3f}")


if __name__ == "__main__":
    df = make_synthetic()
    print(f"synthetic league: {len(df)} rows, seasons {df.season.min()}-{df.season.max()}")
    preds, fitted = walk_forward(df, test_seasons=[2022, 2023], n_sims=1500, maxiter=250)
    summarize(preds)

    last = fitted[2023]
    print("\nLeakage (future-poison) test, 2023 week 9:",
          "PASS" if future_poison_test(df, 2023, 9, last["priors"], last["params"]) else "FAIL")

    attr = component_attribution(preds)
    tot = attr[[f"attr_{g}" for g in GROUPS]].mean()
    print("\nMean absolute error attributed by component (bonus-free points):")
    print((tot / tot.sum()).round(3).to_string())
    print("\nSlice report by position:")
    print(slice_report(attr, "position").round(3).to_string(index=False))
    print("\nResidual signal test:", residual_signal_test(preds))
    preds.to_csv("walk_forward_predictions.csv", index=False)
    print("\nwrote walk_forward_predictions.csv")