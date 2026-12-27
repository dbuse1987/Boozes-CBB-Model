"""Schedule strength, tested alongside the main model (not part of it)."""
import pandas as pd
from model import HOME_EDGE

TEAM_WEIGHT, CONF_WEIGHT = 0.05, 0.05  # starting guesses, not fitted

def ratings(teams, games):
    """Return (team SOS, conference strength), both in net rating points."""
    net = teams.adj_off - teams.adj_def
    rows = []
    for g in games[games.status == "final"].itertuples():
        if g.home not in net.index or g.away not in net.index:
            continue
        margin = g.home_points - g.away_points - (0 if g.neutral else HOME_EDGE)
        rows.append((g.home, g.away, margin))
        rows.append((g.away, g.home, -margin))
    r = pd.DataFrame(rows, columns=["team", "opp", "margin"])
    team = r.opp.map(net).groupby(r.team).mean()
    conf, opp_conf = r.team.map(teams.conference), r.opp.map(teams.conference)
    outside = conf != opp_conf  # only games between conferences compare leagues
    league = (r.margin + r.opp.map(net))[outside].groupby(conf[outside]).mean()
    return team, league

def adjustment(teams, sos, home, away, team_w=TEAM_WEIGHT, conf_w=CONF_WEIGHT):
    """Points to add to the home margin."""
    team, league = sos
    t = team.get(home, 0) - team.get(away, 0)
    c = league.get(teams.conference[home], 0) - league.get(teams.conference[away], 0)
    return team_w * t + conf_w * c
