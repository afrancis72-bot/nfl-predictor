"""Historical PREGAME NFL data, 2021 on. Python 3.10+, standard library only.

  python pregame_data.py collect DATA        download (cached, resumable; weather is slow)
  python pregame_data.py build DATA OUT      write pregame_*.csv and coverage.csv
  python pregame_data.py audit DATA OUT      compare with what happened (never an input)

Grade on every row:
  A  the source carries a time, and that time is before the cutoff
  B  official pregame record by league rule, but this copy carries no time
  C  inferred from A and B rows by a fixed rule
Anything else is left out and counted as missing in coverage.csv.
"""
import csv
import datetime as dt
import hashlib
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SEASONS = range(2021, 2027)
CUTOFF_MIN = 60       # decision time before kickoff; inactives are announced at 90
MAX_CHART_AGE_H = 72  # an older depth-chart snapshot counts as missing
NBM_DELAY_H = 2       # hours after its nominal run time before a forecast is public
UTC = dt.timezone.utc
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
IEM = ("https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station={}&model=NBS"
       "&sts={}-09-01T00:00Z&ets={}-02-20T00:00Z&format=csv")
# Built here because nflverse `roof` is recorded on game day and has errors in neutral games.
DOME = {"DET00", "LAX01", "MIN01", "NOR00", "VEG00"}
RETRACTABLE = {"ATL97", "DAL00", "HOU00", "IND00", "PHO00"}
STATION = {"BAL00": "KBWI", "BOS00": "KPVD", "BUF00": "KBUF", "CAR00": "KCLT", "CHI98": "KMDW",
           "CIN00": "KCVG", "CLE00": "KCLE", "DEN00": "KDEN", "GNB00": "KGRB", "JAX00": "KJAX",
           "KAN00": "KMCI", "MIA00": "KMIA", "NAS00": "KBNA", "NYC01": "KEWR", "PHI00": "KPHL",
           "PIT00": "KPIT", "SEA00": "KSEA", "SFO01": "KSJC", "TAM00": "KTPA", "WAS00": "KDCA"}
# Neutral-site rows often carry the home team's usual stadium; only these are trusted.
NEUTRAL_OK = {"2021_01_GB_NO", "2022_11_CLE_BUF"}


# ---------- time ----------
def kickoff(gameday, gametime):
    """nflverse gametime is US Eastern, wherever the game is. Returns UTC."""
    t = dt.datetime.fromisoformat(f"{gameday}T{gametime}")

    def sunday(month, nth):
        d = dt.datetime(t.year, month, 1, 2)
        return d + dt.timedelta(days=(6 - d.weekday()) % 7 + 7 * (nth - 1))
    dst = sunday(3, 2) <= t < sunday(11, 1)
    return (t + dt.timedelta(hours=4 if dst else 5)).replace(tzinfo=UTC)


def when(text):
    t = dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def write(path, cols, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)


def load_games(data):
    out = []
    for g in read(data / "games.csv"):
        if int(g["season"]) in SEASONS and g["gametime"]:
            g["ko"] = kickoff(g["gameday"], g["gametime"])
            g["cutoff"] = g["ko"] - dt.timedelta(minutes=CUTOFF_MIN)
            out.append(g)
    return out


# ---------- collect ----------
def fetch(url, path, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-data-collector"})
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
            if body[:8] == b"Too many":
                raise OSError("rate limited")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(path)
            return
        except OSError as e:
            print(f"  retry {i + 1}: {path.name}: {e}", flush=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError(f"could not fetch {url}")


def collect(data):
    data.mkdir(parents=True, exist_ok=True)
    fetch(GAMES, data / "games.csv")
    last = max(SEASONS)
    for y in SEASONS:
        for d, f in (("depth_charts", "depth_charts"), ("injuries", "injuries"),
                     ("weekly_rosters", "roster_weekly")):
            p = data / f"{f}_{y}.csv"
            if y == last or not p.exists():
                fetch(f"{NFLVERSE}/{d}/{p.name}", p)
    # The current injury file has no times, so run this daily: our own copies become the proof.
    now, arch = dt.datetime.now(UTC), data / "injury_archive"
    arch.mkdir(exist_ok=True)
    new = (data / f"injuries_{last}.csv").read_bytes()
    old = sorted(arch.glob("*.csv"))
    if not old or hashlib.sha256(old[-1].read_bytes()).digest() != hashlib.sha256(new).digest():
        (arch / f"{now:%Y%m%dT%H%M%SZ}_{last}.csv").write_bytes(new)
    need = {(STATION[g["stadium_id"]], int(g["season"])) for g in load_games(data)
            if g["stadium_id"] in STATION}
    for st, y in sorted(need, key=lambda x: (x[1], x[0])):
        p = data / f"nbs_{st}_{y}.csv"
        if y == last or not p.exists():
            print("weather", st, y, flush=True)
            fetch(IEM.format(st, y, y + 1), p)
            time.sleep(6)


# ---------- build ----------
def team_games(games):
    for g in games:
        for side in ("home", "away"):
            yield g, g[f"{side}_team"]


def build_injuries(data, games):
    tg = {(g["season"], g["week"], t): g for g, t in team_games(games)}
    seen = {}  # (season, week, gsis id, status) -> first time our own archive held it
    for p in sorted((data / "injury_archive").glob("*.csv")):
        t = dt.datetime.strptime(p.name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        for r in read(p):
            seen.setdefault((r["season"], r["week"], r["gsis_id"], r["report_status"]), t)
    out, dropped = [], Counter()
    for y in SEASONS:
        for r in read(data / f"injuries_{y}.csv"):
            g = tg.get((r["season"], r["week"], r["team"]))
            if not g or not r["gsis_id"]:
                dropped[y, "no game or id"] += 1
                continue
            t = when(r["date_modified"]) if r.get("date_modified") else None
            if t and t > g["cutoff"]:
                dropped[y, "published after cutoff"] += 1
                continue
            if not t:
                t = seen.get((r["season"], r["week"], r["gsis_id"], r["report_status"]))
                t = t if t and t <= g["cutoff"] else None
            out.append(dict(season=r["season"], week=r["week"], game_id=g["game_id"],
                            team=r["team"], gsis_id=r["gsis_id"], position=r["position"],
                            status=r["report_status"], practice=r["practice_status"],
                            published=t.isoformat() if t else "", grade="A" if t else "B"))
    return out, dropped


def build_active(data, games):
    tg = {(g["season"], g["week"], t): g for g, t in team_games(games)}
    out, espn = {}, {}
    for y in SEASONS:
        for r in read(data / f"roster_weekly_{y}.csv"):
            if r["espn_id"] and r["gsis_id"]:
                espn[r["espn_id"]] = r["gsis_id"]
            g = tg.get((r["season"], r["week"], r["team"]))
            if g and r["gsis_id"] and r["status"] in ("ACT", "INA"):
                out[g["game_id"], r["team"], r["gsis_id"]] = dict(
                    season=r["season"], week=r["week"], game_id=g["game_id"], team=r["team"],
                    gsis_id=r["gsis_id"], position=r["position"], status=r["status"], grade="B")
    return list(out.values()), espn


def build_depth(data, games, espn):
    out = {}

    def add(g, team, pid, pos, rank, t, grade):
        out.setdefault((g["game_id"], team, pid, pos), dict(
            season=g["season"], week=g["week"], game_id=g["game_id"], team=team, gsis_id=pid,
            position=pos, rank=int(rank), snapshot=t, grade=grade))
    for y in SEASONS:
        path = data / f"depth_charts_{y}.csv"
        mine = [(g, t) for g, t in team_games(games) if int(g["season"]) == y]
        with open(path, encoding="utf-8") as fh:
            timed = fh.readline().startswith("dt,")
        if not timed:  # weekly official chart, no time
            tg = {(g["week"], t): g for g, t in mine}
            for r in read(path):
                g = tg.get((r["week"], r["club_code"]))
                if g and r["gsis_id"] and r["formation"] in ("Offense", "Defense"):
                    add(g, r["club_code"], r["gsis_id"], r["depth_position"], r["depth_team"],
                        "", "B")
            continue
        snaps = defaultdict(set)
        for r in read(path):
            snaps[r["team"]].add(r["dt"])
        pick = defaultdict(list)
        for g, t in mine:
            ok = [s for s in snaps[t] if when(s) <= g["cutoff"]]
            if ok and g["cutoff"] - when(max(ok)) <= dt.timedelta(hours=MAX_CHART_AGE_H):
                pick[max(ok), t].append(g)
        for r in read(path):
            pid = r["gsis_id"] or espn.get(r["espn_id"])
            for g in pick.get((r["dt"], r["team"]), ()) if pid else ():
                add(g, r["team"], pid, r["pos_abb"], r["pos_rank"], r["dt"], "A")
    return list(out.values())


def choose_starter(chart, active, out):
    """First QB on the pregame chart who is active and not ruled out. None if unresolved.
    chart: [(rank, id)]; active: set of active QB ids, or None if unknown; out: set of ids."""
    order = [q for _, q in sorted(chart)]
    ok = [q for q in order if q not in out and (active is None or q in active)]
    if ok:
        return ok[0], "chart QB1" if ok[0] == order[0] else "QB1 unavailable, next on chart"
    rest = (active or set()) - out
    return (rest.pop(), "only active QB, not on chart") if len(rest) == 1 else (None, "unresolved")


def build_starters(games, depth, active, injuries):
    chart, act, out, has = defaultdict(list), defaultdict(set), defaultdict(set), set()
    limited = set()
    for r in depth:
        if r["position"] == "QB":
            chart[r["game_id"], r["team"]].append((r["rank"], r["gsis_id"]))
    for r in active:
        has.add((r["game_id"], r["team"]))
        if r["position"] == "QB" and r["status"] == "ACT":
            act[r["game_id"], r["team"]].add(r["gsis_id"])
    for r in injuries:
        if r["status"] in ("Out", "Doubtful"):
            out[r["game_id"], r["team"]].add(r["gsis_id"])
        elif r["status"] == "Questionable":
            limited.add((r["game_id"], r["gsis_id"]))
    rows = []
    for g, t in team_games(games):
        k = (g["game_id"], t)
        if not chart[k]:
            continue
        q, how = choose_starter(chart[k], act[k] if k in has else None, out[k])
        if q:
            clear = how == "chart QB1" and (g["game_id"], q) not in limited
            rows.append(dict(season=g["season"], week=g["week"], game_id=g["game_id"], team=t,
                             qb_id=q, method=how, confidence="clear" if clear else "check",
                             active_list_used=k in has, grade="C"))
    return rows


def pick_forecast(rows, ko, cutoff):
    """Newest run public by the cutoff; of its hours, the one nearest kickoff."""
    ok = [r for r in rows if when(r["runtime"]) + dt.timedelta(hours=NBM_DELAY_H) <= cutoff
          and r["wsp"] and r["tmp"]]
    if not ok:
        return None
    run = max(r["runtime"] for r in ok)
    best = min((r for r in ok if r["runtime"] == run), key=lambda r: abs(when(r["ftime"]) - ko))
    near = abs(when(best["ftime"]) - ko) <= dt.timedelta(hours=3)
    return best if near and cutoff - when(run) <= dt.timedelta(hours=36) else None


def build_weather(data, games):
    out, by = [], defaultdict(list)
    for g in games:
        sid = g["stadium_id"]
        trusted = g["location"] == "Home" or g["game_type"] == "SB" or g["game_id"] in NEUTRAL_OK
        if g["game_id"] == "2022_11_CLE_BUF":
            sid = "DET00"
        row = dict(season=g["season"], week=g["week"], game_id=g["game_id"], roof="", station="",
                   issued="", valid="", wind_mph="", gust_mph="", temp_f="", grade="")
        if not trusted:
            continue  # foreign or uncertain site: missing
        if sid in DOME:
            out.append(dict(row, roof="dome", grade="A"))
        elif sid in RETRACTABLE:
            out.append(dict(row, roof="retractable", grade="B"))  # open/closed unknown pregame
        elif sid in STATION:
            by[STATION[sid], g["season"]].append((g, dict(row, roof="outdoors",
                                                          station=STATION[sid])))
    for (st, y), gs in by.items():
        p = data / f"nbs_{st}_{y}.csv"
        if not p.exists():
            continue
        days = defaultdict(list)
        for r in read(p):
            days[r["runtime"][:10]].append(r)
        for g, row in gs:
            near = [r for d in range(3) for r in
                    days[f"{g['cutoff'] - dt.timedelta(days=d):%Y-%m-%d}"]]
            f = pick_forecast(near, g["ko"], g["cutoff"])
            if f:
                mph = lambda k: round(float(f[k]) * 1.15078, 1) if f[k] else ""
                out.append(dict(row, issued=f["runtime"], valid=f["ftime"], wind_mph=mph("wsp"),
                                gust_mph=mph("gst"), temp_f=f["tmp"], grade="A"))
    return out


def validate(games, tables):
    """Stop rather than write anything that breaks the pregame rule."""
    cut = {g["game_id"]: g["cutoff"] for g in games}
    for name, col in (("injuries", "published"), ("depth", "snapshot"), ("weather", "issued")):
        for r in tables[name]:
            if r[col] and when(r[col]) > cut[r["game_id"]]:
                raise ValueError(f"{name}: after cutoff: {r}")
            if r["grade"] == "A" and not r[col] and r.get("roof") != "dome":
                raise ValueError(f"{name}: grade A without a time: {r}")
    for name, key in (("starters", ("game_id", "team")), ("weather", ("game_id",)),
                      ("active", ("game_id", "team", "gsis_id"))):
        n = Counter(tuple(r[k] for k in key) for r in tables[name])
        if n and max(n.values()) > 1:
            raise ValueError(f"{name}: duplicates, e.g. {n.most_common(1)}")


def build(data, out):
    out.mkdir(parents=True, exist_ok=True)
    games = load_games(data)
    injuries, dropped = build_injuries(data, games)
    active, espn = build_active(data, games)
    depth = build_depth(data, games, espn)
    T = dict(injuries=injuries, active=active, depth=depth, weather=build_weather(data, games),
             starters=build_starters(games, depth, active, injuries))
    validate(games, T)
    for k, rows in T.items():
        if rows:
            write(out / f"pregame_{k}.csv", list(rows[0]), rows)
    played = [g for g in games if g["result"]]
    cov = []
    for y in SEASONS:
        ids = {g["game_id"] for g in played if int(g["season"]) == y}
        for k, rows in T.items():
            per = 1 if k == "weather" else 2
            units = {(r["game_id"], r.get("team")): r["grade"] for r in rows
                     if r["game_id"] in ids}
            mixed = Counter(r["grade"] for r in rows if r["game_id"] in ids)
            cov.append(dict(season=y, table=k, expected=per * len(ids), covered=len(units),
                            missing=per * len(ids) - len(units),
                            rows_A=mixed["A"], rows_B=mixed["B"], rows_C=mixed["C"]))
    write(out / "coverage.csv", list(cov[0]), cov)
    for c in cov:
        print(c)
    print("injury rows dropped:", dict(dropped))
    return T


def audit(data, out):
    """RETROSPECTIVE. Measures how good the pregame tables were. Never feed this to a model."""
    games = {g["game_id"]: g for g in load_games(data) if g["result"]}
    hit, misses = defaultdict(list), []
    for r in read(out / "pregame_starters.csv"):
        g = games.get(r["game_id"])
        if g:
            real = g["home_qb_id" if r["team"] == g["home_team"] else "away_qb_id"]
            hit[r["season"], r["confidence"]].append(real == r["qb_id"])
            if real != r["qb_id"]:
                misses.append(dict(game_id=r["game_id"], team=r["team"], predicted=r["qb_id"],
                                   actual=real, method=r["method"]))
    for k, v in sorted(hit.items()):
        print("starter", *k, f"{sum(v)}/{len(v)} = {sum(v) / len(v):.1%}")
    if misses:
        write(out / "RETROSPECTIVE_starter_misses.csv", list(misses[0]), misses)
    err = defaultdict(list)
    for r in read(out / "pregame_weather.csv"):
        g = games.get(r["game_id"])
        if g and r["wind_mph"] and g["wind"] and g["temp"]:
            err[r["season"]].append((float(r["wind_mph"]) - float(g["wind"]),
                                     float(r["temp_f"]) - float(g["temp"])))
    for y, v in sorted(err.items()):
        n = len(v)
        print("weather", y, "games", n,
              *(f"{name} bias {sum(x[i] for x in v) / n:+.1f} avg miss "
                f"{sum(abs(x[i]) for x in v) / n:.1f}" for i, name in ((0, "wind mph"), (1, "temp F"))))


# ---------- hand-off to def_engine (which is not modified) ----------
def starters_for(out, clear_only=False):
    return {(r["game_id"], r["team"]): r["qb_id"] for r in read(Path(out) / "pregame_starters.csv")
            if not clear_only or r["confidence"] == "clear"}


def apply_weather(team_games_, out):
    """Replace game-day weather and roof with pregame values. Unknown becomes None (neutral)."""
    w = {r["game_id"]: r for r in read(Path(out) / "pregame_weather.csv")}
    ids = {}
    for gid in w:
        s, wk, away, home = gid.split("_")
        ids[int(s), int(wk), away] = ids[int(s), int(wk), home] = gid
    for g in team_games_:
        r = w.get(ids.get((g.pre.season, g.pre.week, g.pre.team)))
        g.pre.roof = r["roof"] if r and r["roof"] != "retractable" else None
        g.pre.wind = float(r["wind_mph"]) if r and r["wind_mph"] else None
        g.pre.temp = float(r["temp_f"]) if r and r["temp_f"] else None
    return team_games_


if __name__ == "__main__":
    cmd, *paths = sys.argv[1:] or ["help"]
    need = {"collect": 1, "build": 2, "audit": 2}.get(cmd)
    if need != len(paths):
        sys.exit(__doc__)
    {"collect": collect, "build": build, "audit": audit}[cmd](*map(Path, paths))