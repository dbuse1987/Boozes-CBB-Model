import math
import pandas as pd

HOME_EDGE = 3.0
H2H_WEIGHT = 0.2  # share of the past-meeting surprise to carry forward
# Starting assumptions, not fitted values: tune them against the track record
OFF_K, DEF_K = 250, 800  # higher = pull 3P% harder toward expected
REST_POINTS, REST_CAP = 0.4, 4  # points per extra day of rest, days counted
FORM_WEIGHT = 0.25  # share of recent over/under-performance applied; 0 turns it off
FORM_HALF_LIFE = 30  # days for a game to count half as much
FORM_PRIOR = 5  # phantom "as expected" games, keeps small samples near zero
MARGIN_SCALE = 1.15  # stretches margins that run short on favorites; 1.0 turns it off

def rest_days(games, team, start):
    start = pd.Timestamp(start)
    played = pd.to_datetime(games[(games.home == team) | (games.away == team)].start, utc=True)
    prior = played[played < start]
    if prior.empty:
        return REST_CAP
    days = (start.tz_convert("America/New_York").date() - prior.max().tz_convert("America/New_York").date()).days
    return min(days, REST_CAP)

def base(h, a, neutral, avg):
    """Home margin and total from two team rows."""
    poss = (h["tempo"] + a["tempo"]) / 2
    margin = ((h["adj_off"] - h["adj_def"]) - (a["adj_off"] - a["adj_def"])) * poss / 100
    total = (h["adj_off"] + h["adj_def"] + a["adj_off"] + a["adj_def"] - 2 * avg) * poss / 100
    return margin + (0 if neutral else HOME_EDGE), total

def recent_form(teams, games, team, start, avg):
    """Recency-weighted points a team has beaten (+) or missed (-) its rating by."""
    start = pd.Timestamp(start)
    mine = games[(games.status == "final") & ((games.home == team) | (games.away == team))]
    total = weights = 0.0
    for g in mine.itertuples():
        played = pd.to_datetime(g.start, utc=True)
        if played >= start or g.home not in teams.index or g.away not in teams.index:
            continue
        expected, _ = base(teams.loc[g.home], teams.loc[g.away], g.neutral, avg)
        miss = g.home_points - g.away_points - expected
        if g.away == team:
            miss = -miss
        w = 0.5 ** ((start - played).days / FORM_HALF_LIFE)
        total += w * miss
        weights += w
    return total / (weights + FORM_PRIOR)

def predict(teams, games, home, away, neutral, weight=H2H_WEIGHT, start=None, extras=True,
            shift_weight=1.0, form_weight=FORM_WEIGHT, scale=MARGIN_SCALE):
    """teams: DataFrame indexed by team. games: this season's games."""
    avg = teams["adj_off"].mean()
    margin, total = base(teams.loc[home], teams.loc[away], neutral, avg)
    past = games[(games.status == "final") & (
        ((games.home == home) & (games.away == away)) | ((games.home == away) & (games.away == home)))]
    miss_m, miss_t = [], []
    for g in past.itertuples():
        m, t = base(teams.loc[g.home], teams.loc[g.away], g.neutral, avg)
        sign = 1 if g.home == home else -1
        miss_m.append(sign * (g.home_points - g.away_points - m))
        miss_t.append(g.home_points + g.away_points - t)
    n = len(miss_m)
    if n:  # one meeting counts half as much as many would
        shrink = weight * n / (n + 1)
        margin += shrink * sum(miss_m) / n
        total += shrink * sum(miss_t) / n
    if extras:
        h, a = teams.loc[home], teams.loc[away]
        def shifted(r):
            return {"adj_off": r["adj_off"] + r["off_shift"], "adj_def": r["adj_def"] + r["def_shift"], "tempo": r["tempo"]}
        new_m, new_t = base(shifted(h), shifted(a), neutral, avg)
        old_m, old_t = base(h, a, neutral, avg)
        margin += shift_weight * (new_m - old_m)
        total += shift_weight * (new_t - old_t)
        if start is not None:
            margin += REST_POINTS * (rest_days(games, home, start) - rest_days(games, away, start))
            if form_weight:
                margin += form_weight * (recent_form(teams, games, home, start, avg)
                                         - recent_form(teams, games, away, start, avg))
    if extras:  # extras=False stays unscaled, as the comparison model
        margin *= scale
    return margin, total, n

def win_prob(margin):
    return 1 / (1 + math.exp(-margin / 6.5))
