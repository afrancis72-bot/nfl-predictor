"""Source-dated league NBA injury reports for the unified NBA prop model.

Retrieve a *real official* NBA PDF, inspect its player rows, and remove only
explicitly OUT/Doubtful players. The absence of a name is UNKNOWN, not ACTIVE.
Never backfill a past target game with a future injury report.
"""
from __future__ import annotations
from datetime import date,datetime,timedelta
from io import BytesIO
from zoneinfo import ZoneInfo
import re
import unicodedata

import pandas as pd
import requests
from pypdf import PdfReader

PDF_ROOT="https://ak-static.cms.nba.com/referee/injury"
EASTERN=ZoneInfo("America/New_York")
TEAM_NAMES={
    "Atlanta Hawks":"ATL","Boston Celtics":"BOS","Brooklyn Nets":"BKN",
    "Charlotte Hornets":"CHA","Chicago Bulls":"CHI",
    "Cleveland Cavaliers":"CLE","Dallas Mavericks":"DAL",
    "Denver Nuggets":"DEN","Detroit Pistons":"DET",
    "Golden State Warriors":"GSW","Houston Rockets":"HOU",
    "Indiana Pacers":"IND","LA Clippers":"LAC",
    "Los Angeles Clippers":"LAC","Los Angeles Lakers":"LAL",
    "Memphis Grizzlies":"MEM","Miami Heat":"MIA",
    "Milwaukee Bucks":"MIL","Minnesota Timberwolves":"MIN",
    "New Orleans Pelicans":"NOP","New York Knicks":"NYK",
    "Oklahoma City Thunder":"OKC","Orlando Magic":"ORL",
    "Philadelphia 76ers":"PHI","Phoenix Suns":"PHX",
    "Portland Trail Blazers":"POR","Sacramento Kings":"SAC",
    "San Antonio Spurs":"SAS","Toronto Raptors":"TOR",
    "Utah Jazz":"UTA","Washington Wizards":"WAS",
}
STATUSES={"Out","Doubtful","Questionable","Probable","Available"}
EXCLUDE={"Out","Doubtful"}


def normalize_person(name):
    s=unicodedata.normalize("NFKD",str(name))
    s="".join(c for c in s if not unicodedata.combining(c))
    s=s.replace("’","'").casefold()
    return re.sub(r"[^a-z0-9]","",s)


def _name_from_pdf(label):
    # League injury reports display family name first.
    s=" ".join(str(label).split())
    if "," not in s:
        raise ValueError("Official NBA player-name field missing comma")
    family,first=s.split(",",1)
    return " ".join((first.strip(),family.strip()))


def _team_header(line):
    """Allow variable PDF kerning, including missing spaces in team names."""
    prefix=line.split(",",1)[0]
    for full_name,abbrev in sorted(TEAM_NAMES.items(),key=lambda item:-len(item[0])):
        letters=re.sub(r"\s+","",full_name)
        pattern=r"(?<![A-Za-z])"+r"\s*".join(map(re.escape,letters))+r"(?![A-Za-z])"
        if re.search(pattern,prefix,re.I):
            return abbrev
    return None


def _not_submitted(line):
    return bool(re.search(r"(?<![A-Za-z])NOT\s*YET\s*SUBMITTED(?![A-Za-z])",line,re.I))


def _ordered_report_lines(content):
    """Orient each page using the printed title/column header/footer.

    A layout extractor may return bottom-first or top-first lines depending
    on its version and the source PDF. Never infer orientation from a
    player's status or silently carry context backwards through a page.
    """
    lines=[line for line in content.splitlines() if line.strip()]
    normalized=[" ".join(line.split()) for line in lines]
    headers=[i for i,line in enumerate(normalized)
             if re.search(r"\bInjury\s+Report\s*:",line,re.I)
             or ("Matchup" in line and "PlayerName" in line.replace(" ","")
                 and "CurrentStatus" in line.replace(" ",""))]
    footers=[i for i,line in enumerate(normalized)
             if re.fullmatch(r"Page\s*\d+\s*of\s*\d+",line,re.I)]
    body=[i for i,line in enumerate(normalized)
          if i not in headers and i not in footers and
          (re.search(r"\b[A-Z]{2,3}@[A-Z]{2,3}\b",line)
           or _not_submitted(line)
           or any(re.search(r"(?<!\w)"+re.escape(status)+r"(?!\w)",line)
                  for status in STATUSES)
           or _team_header(line) is not None)]
    if not body:
        raise ValueError("Official NBA injury report page has no recognizable table rows")
    forward=bool(headers or footers) and all(i<min(body) for i in headers) and all(i>max(body) for i in footers)
    backward=bool(headers or footers) and all(i>max(body) for i in headers) and all(i<min(body) for i in footers)
    if forward==backward:
        raise ValueError("Official NBA injury report page reading order is ambiguous")
    if backward:
        lines.reverse()
    return lines


def parse_official_injury_pdf(blob, *, target_games, document_date,
                              allow_partial=False):
    """Read genuine league table columns; never guess a player's team.

    Determine each page's reading direction from its printed header/footer.
    Carry context only in visual reading order, including across page breaks.
    """
    if not isinstance(blob,(bytes,bytearray)) or not blob.startswith(b"%PDF"):
        raise ValueError("NBA injury source did not return a PDF")
    reader=PdfReader(BytesIO(blob))
    if not 1<=len(reader.pages)<=40:
        raise ValueError("Unexpected NBA official report page count")
    games={str(x).upper() for x in target_games}
    all_records=[]
    current_game=None
    current_team=None
    observed_games=set()
    observed_teams=set()
    unsubmitted_teams=set()
    for page in reader.pages:
        content=page.extract_text(extraction_mode="layout")
        if not content:
            raise ValueError("Official NBA injury report text could not be read")
        for line in _ordered_report_lines(content):
            if "Report:" in line and "Injury" in line:
                continue
            if "Matchup" in line and "Player" in line and "Status" in line:
                continue
            pieces=[x.strip() for x in re.split(r" {3,}",line.strip()) if x.strip()]
            if not pieces:
                continue
            # PDF layout can separate the two words of a team name with
            # several spaces. Identify the TEAM on the full visual row,
            # not an arbitrary whitespace-fragmented cell.
            normalized_line=" ".join(line.split())
            for seg in pieces:
                m=re.search(r"\b([A-Z]{2,3}@[A-Z]{2,3})\b",seg)
                if m:
                    new_game=m.group(1)
                    if new_game!=current_game:
                        current_team=None
                        current_game=new_game
            abbrev=_team_header(normalized_line)
            if abbrev:
                if current_game is None or abbrev not in current_game.split("@"):
                    raise ValueError("Official NBA team header does not belong to verified matchup: "+normalized_line[:100])
                current_team=abbrev
            if current_game in games:
                observed_games.add(current_game)
                if current_team:
                    observed_teams.add((current_game,current_team))
                if _not_submitted(normalized_line):
                    if current_team is None:
                        raise ValueError("Unsubmitted NBA team lacks verified matchup context")
                    # One unsubmitted team is not a reason to discard OTHER
                    # games with complete official source records.
                    unsubmitted_teams.add((current_game,current_team))
                    if not allow_partial:
                        raise ValueError(
                            "Selected NBA team's official game-day injury "
                            "report has not been submitted")
                    continue
            for i,item in enumerate(pieces):
                if item not in STATUSES or i<1:
                    continue
                label=pieces[i-1]
                # Source PDF's variable kerning can put three or more spaces
                # BETWEEN last/first names, so column-based splitting may
                # yield ["Mobley,", "Evan", "Out"]. Rejoin only the precise
                # adjacent comma-terminated family-name token.
                if ("," not in label and i>=2 and
                        pieces[i-2].rstrip().endswith(",")):
                    label=pieces[i-2]+" "+label
                # Players such as Udeh Jr., Ernest may be laid out as
                # ["Udeh", "Jr.,Ernest", "Out"]. Preserve full surname.
                if (i>=2 and re.match(
                        r"^(?:Jr\.?|Sr\.?|II|III|IV|V),",label,re.I)
                        and "," not in pieces[i-2]):
                    label=pieces[i-2]+" "+label
                if "," not in label:
                    raise ValueError("Official NBA status row lacks a reliable player-name field")
                if current_game is None or current_team is None:
                    raise ValueError("Official injury row lacks verified team/game context: "+normalized_line[:120])
                if current_team not in current_game.split("@"):
                    raise ValueError("Official NBA player row team does not belong to matchup")
                if current_game not in games:
                    break
                player=_name_from_pdf(label)
                all_records.append({
                    "game":current_game,"team":current_team,
                    "player":player,"player_key":normalize_person(player),
                    "status":item,
                })
                break
    records=pd.DataFrame(
        all_records,columns=["game","team","player","player_key","status"])
    if records.empty and not allow_partial:
        raise ValueError("No matching player injury rows found in official NBA PDF")
    if records.duplicated(["game","team","player_key"]).any():
        combined=records.groupby(["game","team","player_key"])["status"].nunique()
        if (combined>1).any():
            raise ValueError("Conflicting player injury status in official report")
        records=records.drop_duplicates(["game","team","player_key"])
    actual_games=set(records["game"].astype(str))
    if not actual_games.issubset(games):
        raise ValueError("Cross-game injury rows must not enter this slate")
    incomplete={game for game,_ in unsubmitted_teams}
    submitted={
        game for game in games
        if (game in observed_games and game not in incomplete
            and all((game,team) in observed_teams
                    for team in game.split("@")))}
    pending=games-submitted
    if not allow_partial and pending:
        raise ValueError(
            "Incomplete official NBA injury status for selected matchups: "+
            ", ".join(sorted(pending)))
    # A team with no listed injuries still counts as reported when the
    # official document explicitly names both teams and neither is marked
    # unsubmitted. Return only fully verified matchups.
    records=records.loc[records["game"].isin(submitted)].reset_index(drop=True)
    records.attrs["submitted_games"]=sorted(submitted)
    records.attrs["pending_games"]=sorted(pending)
    records.attrs["unsubmitted_teams"]=sorted(
        (game,team or "UNKNOWN") for game,team in unsubmitted_teams)
    records.attrs["unseen_games"]=sorted(games-observed_games)
    return records


def fetch_current_official_injuries(when:date, *, target_games,
                                    now=None, timeout=8,
                                    get=None):
    """Poll exact dated 15-minute league reports, newest FIRST.

    No opaque API, no invented status, and no assumption that a player absent
    from a published list has been positively certified ACTIVE. Reports for
    future/past games are only used when published on the current date.
    """
    moment=now or datetime.now(EASTERN)
    if moment.tzinfo is None:
        raise ValueError("NBA status check requires timezone-aware clock")
    moment=moment.astimezone(EASTERN)
    if when<moment.date() or when>moment.date()+timedelta(days=1):
        raise ValueError(
            "Official NBA injury verification only supports today's and "
            "tomorrow's games; historical replay needs archived as-of data")
    if not target_games:
        raise ValueError("No NBA matchup to verify for official injuries")
    get=get or requests.get
    quarter=(moment.minute//15)*15
    current=moment.replace(minute=quarter,second=0,microsecond=0)
    errors=[]
    for back in range(8):
        instant=current-timedelta(minutes=15*back)
        suffix=instant.strftime("%Y-%m-%d_%I_%M%p")
        url=f"{PDF_ROOT}/Injury-Report_{suffix}.pdf"
        try:
            r=get(url,timeout=timeout,headers={
                "User-Agent":"TeamAI2Pro/1.0 (public NBA official injury source)"})
            if r.status_code!=200:
                errors.append(f"{suffix}: HTTP {r.status_code}")
                continue
            document=r.content
            statuses=parse_official_injury_pdf(
                document,target_games=target_games,
                document_date=instant.date(),allow_partial=True)
            if not (statuses["game"].isin(target_games)).all():
                raise ValueError("Other NBA game injury records leaked into slate")
            submitted_games=statuses.attrs.get("submitted_games",[])
            pending_games=statuses.attrs.get("pending_games",[])
            if not submitted_games and not pending_games:
                raise ValueError(
                    "Official NBA injury document did not contain the "
                    "selected matchups")
            return statuses,{
                "source_url":url,
                "as_of_eastern":instant.isoformat(),
                "status":("PARTIAL_NBA_REPORT" if pending_games
                          else "OFFICIAL_NBA_REPORT_PARSED"),
                "games_reported":sorted(submitted_games),
                "games_pending":sorted(pending_games),
                "teams_unsubmitted":statuses.attrs.get("unsubmitted_teams",[]),
                "games_unseen":statuses.attrs.get("unseen_games",[]),
                "rows":len(statuses),
                "excluded_statuses":sorted(EXCLUDE),
                "uncertain_statuses":["Questionable","Probable"],
                "healthy_unlisted_are_not_certified":True,
            }
        except (requests.RequestException,ValueError,OSError,KeyError) as exc:
            errors.append(f"{suffix}: {type(exc).__name__}: {str(exc)[:130]}")
    raise ValueError(
        "NBA official injury report unavailable or not reliably parsed. "
        "No injury-unverified 10,000-game projection was generated. "
        "Recent attempts: "+"; ".join(errors[:4]))


def injury_exclusions(statuses, team_map):
    """(excluded player IDs by name+team, flagged uncertain) as name keys."""
    if not isinstance(statuses,pd.DataFrame):
        raise ValueError("Official NBA status rows must be a DataFrame")
    required={"team","player_key","status","game"}
    if not required.issubset(statuses):
        raise ValueError("Official NBA status rows incomplete")
    teams=set(team_map)
    excluded={
        (r.team,r.player_key) for r in statuses.itertuples(index=False)
        if r.team in teams and r.status in EXCLUDE}
    unsure={
        (r.team,r.player_key):r.status for r in statuses.itertuples(index=False)
        if r.team in teams and r.status in {"Questionable","Probable"}}
    return excluded,unsure


def match_excluded_ids(logs,excluded,team_map,when):
    """Bind official family/given names to unique same-team historical IDs."""
    current=logs.loc[logs["date"]<pd.Timestamp(when)].sort_values("date")
    current=current.groupby("player_id",sort=False).tail(1)
    current=current.loc[current["team"].isin(team_map)]
    ids=set()
    unmatched=set(excluded)
    for row in current.itertuples(index=False):
        key=(str(row.team),normalize_person(row.player))
        if key in excluded:
            ids.add(str(row.player_id))
            unmatched.discard(key)
    # Some league OUT players have never appeared in the current season.
    # Unmatched exclusions can safely be logged; they must never create
    # a new player or be applied to a same-surname teammate.
    return sorted(ids),sorted(unmatched)
