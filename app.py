import pandas as pd
import streamlit as st
import picks
import sos
import os
from model import predict as run_model, win_prob, H2H_WEIGHT

# Reruns happen on every click, so remember each prediction until the data or model changes
@st.cache_data(max_entries=20000, show_spinner=False)
def _predict(_teams, _games, version, home, away, neutral, weight, start, extras):
    sides = [home, away]  # only these two teams' games affect the result
    own = _games[_games.home.isin(sides) | _games.away.isin(sides)]
    return run_model(_teams, own, home, away, neutral, weight, start=start, extras=extras)

def predict(teams, games, home, away, neutral, weight=H2H_WEIGHT, start=None, extras=True):
    version = tuple(os.path.getmtime(f) for f in ("teams.csv", "games.csv", "model.py"))
    return _predict(teams, games, version, home, away, neutral, weight, start, extras)

# Saved picks live on GitHub; fetch at most once a minute, and again right after a save
@st.cache_data(ttl=60, show_spinner=False)
def load_picks():
    return picks.load()

@st.cache_data(ttl=60, show_spinner=False)
def load_parlays():
    return picks.load_parlays()

st.title("College basketball predictor")
teams = pd.read_csv("teams.csv").set_index("team")
games, odds = pd.read_csv("games.csv"), pd.read_csv("odds.csv")
confs = sorted(teams.conference.unique())
chosen = st.multiselect("Conferences", confs, default=confs) or confs
pool = sorted(teams[teams.conference.isin(chosen)].index)
weight = st.slider("Head-to-head weight", 0.0, 0.5, H2H_WEIGHT, 0.05)

strength = sos.ratings(teams, games)
with st.expander("Strength of schedule test settings"):
    team_w = st.slider("Team SOS weight", 0.0, 0.25, sos.TEAM_WEIGHT, 0.01)
    conf_w = st.slider("Conference strength weight", 0.0, 0.25, sos.CONF_WEIGHT, 0.01)

def lines(home, away, kind):
    x = odds[(odds.home == home) & (odds.away == away) & (odds.kind == kind)]
    s, t = x.spread.median(), x.total.median()
    return ("-" if pd.isna(s) else f"{s:+.1f}"), ("-" if pd.isna(t) else f"{t:.1f}")

def row(home, away, neutral, start=None):
    m, t, n = predict(teams, games, home, away, neutral, weight, start=start)
    book, market = lines(home, away, "book"), lines(home, away, "market")
    return {"Game": f"{away} {'vs' if neutral else 'at'} {home}",
            "Model spread": f"{home} {-m:+.1f}",
            "SOS test spread": f"{home} {-(m + sos.adjustment(teams, strength, home, away, team_w, conf_w)):+.1f}", "Book spread": book[0], "Market spread": market[0],
            "Model total": f"{t:.1f}", "Book total": book[1], "Market total": market[1],
            "Home win": f"{win_prob(m):.0%}", "Meetings": n}

st.subheader("Upcoming games")
stamp = str(teams["updated"].iloc[0])
if len(stamp) > 10:
    stamp = pd.Timestamp(stamp).tz_convert("America/Chicago").strftime("%a %b %d, %I:%M %p CT")
st.caption(f"Last updated: {stamp}. Times are Central. Spreads are for the home team.")

with st.expander("Filters and sorting"):
    days = st.slider("Days ahead", 1, 14, 3)
    search = st.text_input("Search team").strip().lower()
    order = st.selectbox("Sort by", ["Tip time", "Biggest spread edge", "Biggest total edge", "Best ML value", "Smallest spread edge"])
    spread_min = st.slider("Spread edge threshold (points)", 2.5, 8.0, 6.0, 0.5)
    total_min = st.slider("Total edge threshold (points)", 2.5, 8.0, 7.0, 0.5)
    only_flagged = st.checkbox("Show only flagged games")
    edge_group = st.selectbox("Spread edge size", ["All", "Under 2.5", "2.5 to 3.4", "3.5 to 4.9", "5 to 5.9", "6 and up"])
    high_total = st.checkbox("Total line 145 or higher")
    dogs_only = st.checkbox("Underdog spread picks only")

when = pd.to_datetime(games.start, utc=True)
now = pd.Timestamp.now(tz="UTC")
up = games[(when > now) & (when < now + pd.Timedelta(days=days))
           & (games.home.isin(pool) | games.away.isin(pool))].sort_values("start")
if search:
    up = up[up.home.str.lower().str.contains(search, regex=False)
            | up.away.str.lower().str.contains(search, regex=False)]

adjust = st.session_state.setdefault("adjust", {})  # manual points per (game, side)
def net_adjust(game_id):
    """Points added to the home margin."""
    return adjust.get((game_id, "home"), 0.0) - adjust.get((game_id, "away"), 0.0)

def decimal_odds(a):  # American odds to total payout per 1 staked
    return 1 + (a / 100 if a > 0 else 100 / -a)

def american(d):
    return f"+{(d - 1) * 100:.0f}" if d >= 2 else f"{-100 / (d - 1):.0f}"

has_ml = {"home_ml", "away_ml"} <= set(odds.columns)
card_books = sorted(odds[(odds.kind == "book") & odds.home_ml.notna()].source.unique()) if has_ml else []
ml_book = st.selectbox("Moneyline prices on game cards", ["Best price"] + card_books)
max_dog = st.slider("Longest underdog counted in ML value sort", 100, 1000, 400, 50)

def ml_prices(g):
    """side -> (listed price, book); empty when no moneyline is posted."""
    found = {}
    if has_ml:
        x = odds[(odds.home == g.home) & (odds.away == g.away) & (odds.kind == "book")]
        if ml_book != "Best price":
            x = x[x.source == ml_book]
        for side, column in (("Home", "home_ml"), ("Away", "away_ml")):
            y = x.dropna(subset=[column])
            if len(y):
                best = y.loc[y[column].map(decimal_odds).idxmax()]
                found[side] = (int(best[column]), best.source)
    return found

def best_ml_value(g):
    p = win_prob(predict(teams, games, g.home, g.away, g.neutral, weight, start=g.start)[0] + net_adjust(g.id))
    values = [(p if side == "Home" else 1 - p) * decimal_odds(price) - 1
              for side, (price, _) in ml_prices(g).items() if price <= max_dog]
    return max(values, default=float("-inf"))

slate = []
for g in up.itertuples():
    m, t, _ = predict(teams, games, g.home, g.away, g.neutral, weight, start=g.start)
    x = odds[(odds.home == g.home) & (odds.away == g.away) & (odds.kind == "book")]
    s, tot = x.spread.median(), x.total.median()
    se, te = m + net_adjust(g.id) + s, t - tot  # NaN when there is no line
    if high_total and not tot >= 145:  # also drops games with no total
        continue
    if dogs_only:  # the side the model picks is getting points (s is the home spread)
        if pd.isna(se) or not ((se > 0 and s > 0) or (se < 0 and s < 0)):
            continue
    if edge_group != "All":  # same bands as the track record table
        low, high = {"Under 2.5": (0, 2.5), "2.5 to 3.4": (2.5, 3.5), "3.5 to 4.9": (3.5, 5),
                     "5 to 5.9": (5, 6), "6 and up": (6, float("inf"))}[edge_group]
        if pd.isna(se) or not low <= round(abs(se), 1) < high:
            continue
    if only_flagged and not (abs(se) >= spread_min or abs(te) >= total_min):
        continue
    slate.append((g, s, tot, se, te))
if order == "Best ML value":
    slate.sort(key=lambda r: best_ml_value(r[0]), reverse=True)
elif order == "Smallest spread edge":  # games without a line go last
    slate.sort(key=lambda r: float("inf") if pd.isna(r[3]) else abs(r[3]))
elif order != "Tip time":
    i = 3 if order == "Biggest spread edge" else 4
    slate.sort(key=lambda r: -1 if pd.isna(r[i]) else abs(r[i]), reverse=True)

def edge_text(label, side, edge, limit):
    text = f"{label} edge: {side} {abs(edge):.1f}"
    return f":orange-background[**{text}**]" if abs(edge) >= limit else text

PAGE = 7  # game cards shown at a time
slip = st.session_state.setdefault("slip", {})  # selections waiting to be saved
try:
    players = pd.read_csv("players.csv")
except FileNotFoundError:
    players = None

def keep_adjust(game_id, side, key):
    adjust[(game_id, side)] = st.session_state[key]

def player_panel(g):
    with st.expander("Players and injury adjustment"):
        for side, team in (("home", g.home), ("away", g.away)):
            st.markdown(f"**{team}**")
            if players is not None:
                p = players[(players.team == team) & (players.games > 0)].nlargest(8, "minutes")
                st.dataframe(pd.DataFrame({"Player": p["name"], "Games": p.games, "Starts": p.starts,
                                           "Min": (p.minutes / p.games).round(1),
                                           "Pts": (p.points / p.games).round(1),
                                           "Net rtg": p.net_rating}), hide_index=True)
            key = f"adj_{side}_{g.id}"
            if key not in st.session_state:
                st.session_state[key] = adjust.get((g.id, side), 0.0)
            st.number_input(f"{team} adjustment (points, negative if weakened)", -15.0, 15.0, step=0.5,
                            key=key, on_change=keep_adjust, args=(g.id, side, key))
        if players is None:
            st.caption("Player stats appear after the next data update.")


def choose(g, game, kind, printed, names):
    """Pick a side, then adjust the number to match your book. printed: side -> listed line."""
    key = f"{kind}{g.id}"
    held = slip.get(key)
    if key not in st.session_state:  # restore after the card was filtered or paged away
        st.session_state[key] = held["side"] if held else None
    side = st.radio(f"{kind} pick", list(printed), horizontal=True, key=key, format_func=names.get)
    if side is None:
        slip.pop(key, None)
        return
    line_key = f"line_{key}_{side}"
    if line_key not in st.session_state:
        st.session_state[line_key] = held["number"] if held and held["side"] == side else printed[side]
    number = st.number_input(f"Your book's {kind.lower()} for {names[side].rsplit(' ', 1)[0]}",
                             step=0.5, format="%.1f", key=line_key)
    if kind == "Spread":
        label = f"{g.home if side == 'Home' else g.away} {number:+.1f}"
        line = -number if side == "Away" else number  # always stored as the home spread
    else:
        label, line = f"{side} {number:.1f}", number
    slip[key] = {"id": g.id, "start": g.start, "game": game, "type": kind, "pick": label,
                 "side": side, "line": line, "number": number,
                 "model_margin": round(float(predict(teams, games, g.home, g.away, g.neutral, weight,
                                                     start=g.start)[0]), 2),
                 "adjustment": net_adjust(g.id)}

def choose_ml(g, game):
    """Show book vs. model moneyline and value, and let either side be selected."""
    margin = float(predict(teams, games, g.home, g.away, g.neutral, weight, start=g.start)[0])
    p_home = win_prob(margin + net_adjust(g.id))
    teams_by_side = {"Home": g.home, "Away": g.away}
    chance = {"Home": p_home, "Away": 1 - p_home}
    listed = ml_prices(g)
    st.markdown("**Moneyline**")
    table = []
    for side, team in teams_by_side.items():
        price, book = listed.get(side, (None, None))
        table.append({"Team": team,
                      "Book": "-" if price is None else f"{price:+d} ({book})",
                      "Model": american(1 / min(max(chance[side], 0.001), 0.999)),
                      "Value": "-" if price is None else f"{chance[side] * decimal_odds(price) - 1:+.1%}"})
    st.dataframe(pd.DataFrame(table), hide_index=True)
    key = f"Moneyline{g.id}"
    held = slip.get(key)
    if key not in st.session_state:
        st.session_state[key] = held["side"] if held else None
    side = st.radio("Moneyline pick", list(teams_by_side), horizontal=True, key=key, format_func=teams_by_side.get)
    if side is None:
        slip.pop(key, None)
        return
    line_key = f"line_{key}_{side}"
    if line_key not in st.session_state:
        st.session_state[line_key] = (held["number"] if held and held["side"] == side
                                      else listed.get(side, (None, None))[0])
    price = st.number_input(f"Your book's moneyline for {teams_by_side[side]}", step=5, key=line_key)
    if price is None or -100 < price < 100:
        slip.pop(key, None)
        st.caption("Enter a price of +100 or higher, or -100 or lower.")
        return
    st.caption(f"Value at your price: {chance[side] * decimal_odds(price) - 1:+.1%}")
    slip[key] = {"id": g.id, "start": g.start, "game": game, "type": "Moneyline",
                 "pick": f"{teams_by_side[side]} {price:+.0f}", "side": side, "line": price, "number": price,
                 "model_margin": round(margin, 2), "adjustment": net_adjust(g.id)}

def remove(key):
    slip.pop(key, None)
    st.session_state[key] = None
    for k in [k for k in st.session_state if str(k).startswith(f"line_{key}_")]:
        del st.session_state[k]

def save_slip():
    now = pd.Timestamp.now(tz="UTC")
    open_keys = [k for k, p in slip.items() if pd.Timestamp(p["start"]) > now]
    if st.session_state.get("code") != st.secrets["PASSCODE"]:
        st.session_state["notice"] = ("error", "Wrong passcode.")
        return
    new = [{**{k: v for k, v in slip[key].items() if k != "number"}, "saved_at": now.isoformat()}
           for key in open_keys]
    text = f"Saved {picks.save(new)} picks." if new else "No open picks to save."
    load_picks.clear()
    skipped = len(slip) - len(new)
    if skipped:
        text += f" Skipped {skipped} that already started."
    for key in list(slip):
        remove(key)
    st.session_state["notice"] = ("success", text)

def record(team):
    """Season wins-losses from the finished games in games.csv."""
    done_games = games[games.status == "final"]
    home, away = done_games[done_games.home == team], done_games[done_games.away == team]
    wins = (home.home_points > home.away_points).sum() + (away.away_points > away.home_points).sum()
    return f"{wins}-{len(home) + len(away) - wins}"

show_n = st.session_state.get("show_n", PAGE)
st.markdown(f"**{len(slate)} games match your filters** · showing {min(show_n, len(slate))}")
with st.container():
    for number, (g, s, tot, se, te) in enumerate(slate[:show_n], 1):
        r = row(g.home, g.away, g.neutral, g.start)
        tip = pd.Timestamp(g.start).tz_convert("America/Chicago")
        # Midnight Eastern is how an unannounced tip time usually arrives
        clock = "time TBD" if tip.tz_convert("America/New_York").strftime("%H:%M") == "00:00" else tip.strftime("%I:%M %p").lstrip("0")
        with st.container(border=True):
            st.markdown(f"**{number} of {len(slate)} · {r['Game']}**  \n{tip.strftime('%a %b %d')}, {clock}")
            st.markdown(f"Records: {g.away} {record(g.away)} · {g.home} {record(g.home)}")
            st.markdown(f"Spread: model {r['Model spread']} | book {r['Book spread']}  \n"
                        f"Total: model {r['Model total']} | book {r['Book total']}")
            if net_adjust(g.id):
                adjusted = -float(r["Model spread"].rsplit(" ", 1)[1]) + net_adjust(g.id)
                st.markdown(f"Adjusted model spread: {g.home} {-adjusted:+.1f}")
            if not pd.isna(s):
                st.markdown(edge_text("Spread", g.home if se > 0 else g.away, se, spread_min))
                h = round(s * 2) / 2
                choose(g, r["Game"], "Spread", {"Home": h, "Away": -h},
                       {"Home": f"{g.home} {h:+.1f}", "Away": f"{g.away} {-h:+.1f}"})
            if not pd.isna(tot):
                st.markdown(edge_text("Total", "Over" if te > 0 else "Under", te, total_min))
                n = round(tot * 2) / 2
                choose(g, r["Game"], "Total", {"Over": n, "Under": n},
                       {v: f"{v} {n:.1f}" for v in ("Over", "Under")})
            choose_ml(g, r["Game"])
            player_panel(g)
            if pd.isna(s) and pd.isna(tot):
                st.caption("No book line yet")
            with st.popover("Details"):
                st.write(f"SOS test spread: {r['SOS test spread']}")
                st.write(f"Market spread: {r['Market spread']}, total: {r['Market total']}")
                st.write(f"Home win chance: {r['Home win']}")
    if not slate:
        st.write("No games match these filters.")

if len(slate) > show_n and st.button(f"Show more games ({len(slate) - show_n} left)", use_container_width=True):
    st.session_state["show_n"] = show_n + PAGE
    st.rerun()

st.subheader(f"Your selections ({len(slip)})")
if "notice" in st.session_state:
    level, text = st.session_state.pop("notice")
    getattr(st, level)(text)
for key, p in list(slip.items()):
    left, right = st.columns([5, 1])
    left.markdown(f"**{p['pick']}**  \n{p['game']}")
    right.button("Remove", key=f"rm_{key}", on_click=remove, args=(key,))
if slip:
    st.text_input("Passcode", type="password", key="code")
    st.button("Save picks", type="primary", use_container_width=True, on_click=save_slip)
else:
    st.caption("Pick a side on any game and it will show up here.")

st.subheader("2-team moneyline parlays")

if not {"home_ml", "away_ml"} <= set(odds.columns) or odds.home_ml.isna().all():
    st.caption("Moneylines appear after the next data update.")
else:
    ml = odds[(odds.kind == "book") & odds.home_ml.notna() & odds.away_ml.notna()]
    ml = ml[pd.to_datetime(ml.start, utc=True) > pd.Timestamp.now(tz="UTC")]
    books = sorted(ml.source.unique())
    if not books:
        st.caption("No upcoming moneylines posted.")
    else:
        book = st.selectbox("Sportsbook (both legs must be at the same book)", books)
        trust = st.slider("Trust in model vs. the sportsbook (%)", 0, 100, 50, 5) / 100
        longest = st.slider("Longest underdog leg allowed", 100, 600, 250, 25)
        days = st.slider("Parlay days ahead", 1, 7, 1)
        cutoff = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=days)
        legs, every = [], {}
        for o in ml[ml.source == book].itertuples():
            g = games[(games.home == o.home) & (games.away == o.away) & (games.status != "final")]
            g = g[pd.to_datetime(g.start, utc=True) > pd.Timestamp.now(tz="UTC")]
            if g.empty or pd.to_datetime(o.start, utc=True) > cutoff:
                continue
            g = next(g.itertuples())
            margin = predict(teams, games, g.home, g.away, g.neutral, weight, start=g.start)[0]
            model_p = win_prob(margin + net_adjust(g.id))
            d_home, d_away = decimal_odds(o.home_ml), decimal_odds(o.away_ml)
            book_p = (1 / d_home) / (1 / d_home + 1 / d_away)  # book's vig removed
            p_home = trust * model_p + (1 - trust) * book_p
            for team, price, d, p in ((g.home, o.home_ml, d_home, p_home),
                                      (g.away, o.away_ml, d_away, 1 - p_home)):
                every[team] = {"id": g.id, "start": g.start, "team": team, "price": int(price), "p": float(p),
                               "side": "Home" if team == g.home else "Away"}
                if price <= longest and p * d > 1:  # each leg needs value on its own
                    legs.append({"id": g.id, "name": f"{team} {price:+.0f}", "d": d, "p": p})
        rows = [{"Leg 1": a["name"], "Leg 2": b["name"], "Payout": american(a["d"] * b["d"]),
                 "Win chance": f"{a['p'] * b['p']:.0%}",
                 "Expected value": a["p"] * b["p"] * a["d"] * b["d"] - 1}
                for i, a in enumerate(legs) for b in legs[i + 1:] if a["id"] != b["id"]]
        if rows:
            top = pd.DataFrame(rows).nlargest(10, "Expected value")
            top["Expected value"] = top["Expected value"].map("{:+.1%}".format)
            st.dataframe(top, hide_index=True)
        else:
            st.caption("No two legs show value with these settings.")

        with st.expander("Save a parlay to my track record"):
            picked = []
            for n in (1, 2):
                team = st.selectbox(f"Leg {n}", list(every), index=None, key=f"save_leg{n}")
                if team:
                    price = st.number_input(f"{team} moneyline at {book}", -5000, 5000, every[team]["price"], 5,
                                            key=f"save_ml_{n}_{book}_{team}")
                    picked.append((every[team], price))
            code = st.text_input("Passcode", type="password", key="parlay_code")
            if st.button("Save parlay"):
                if code != st.secrets["PASSCODE"]:
                    st.error("Wrong passcode.")
                elif len(picked) < 2 or picked[0][0]["id"] == picked[1][0]["id"]:
                    st.error("Choose two teams from different games.")
                elif any(-100 < price < 100 for _, price in picked):
                    st.error("Moneylines are +100 or higher, or -100 or lower.")
                else:
                    entry = {"saved_at": pd.Timestamp.now(tz="UTC").isoformat(), "book": book}
                    for n, (x, price) in enumerate(sorted(picked, key=lambda i: i[0]["id"]), 1):
                        entry.update({f"id{n}": x["id"], f"start{n}": x["start"], f"team{n}": x["team"],
                                    f"side{n}": x["side"], f"ml{n}": price})
                    entry["payout"] = round(decimal_odds(picked[0][1]) * decimal_odds(picked[1][1]), 4)
                    entry["win_chance"] = round(picked[0][0]["p"] * picked[1][0]["p"], 4)
                    if picks.save_parlay(entry):
                        load_parlays.clear()
                        st.success("Parlay saved.")
                    else:
                        st.warning("One of those games already started.")

        with st.expander("Check my own parlay prices"):
            chances = []
            for n in (1, 2):
                p = st.number_input(f"Leg {n} win chance (%)", 1, 99, 60, key=f"parlay_p{n}") / 100
                price = st.number_input(f"Leg {n} moneyline", -5000, 5000, -110, 5, key=f"parlay_ml{n}")
                chances.append((p, price))
            if any(-100 < price < 100 for _, price in chances):
                st.caption("Moneylines are +100 or higher, or -100 or lower.")
            else:
                d = decimal_odds(chances[0][1]) * decimal_odds(chances[1][1])
                p = chances[0][0] * chances[1][0]
                st.markdown(f"Pays {american(d)} · needs {1 / d:.0%} · you estimate {p:.0%} · "
                            f"expected value {p * d - 1:+.1%}")

st.subheader("Any matchup")
home = st.selectbox("Home team", pool, index=0)
away = st.selectbox("Away team", sorted(teams.index), index=1)
neutral = st.checkbox("Neutral site")
if home != away:
    st.dataframe(pd.DataFrame([row(home, away, neutral)]).T.astype(str))

st.subheader("Power rankings")
rank = teams.loc[pool].copy()
rank["net"] = rank.adj_off - rank.adj_def
st.dataframe(rank.sort_values("net", ascending=False)[["conference", "net", "adj_off", "adj_def", "tempo"]].round(1))

st.subheader("Model track record")
done = pd.read_csv("predictions.csv").dropna(subset=["actual"])

def summary(name, x, pred, line, actual):
    edge, result = x[pred] - x[line], x[actual] - x[line]
    wins, losses = int((edge * result > 0).sum()), int((edge * result < 0).sum())
    pushes = int(((result == 0) & (edge != 0)).sum())
    gap = "-"
    if len(x):
        diff = (x[pred] - x[actual]).abs().mean() - (x[line] - x[actual]).abs().mean()
        gap = "Even" if abs(diff) < 0.05 else f"{'Book' if diff > 0 else 'Model'} by {abs(diff):.1f}"
    return {"Edge": name, "Games": len(x), "W-L-P": f"{wins}-{losses}-{pushes}",
            "Win %": f"{wins / (wins + losses):.0%}" if wins + losses else "-",
            "Units": f"{wins * 100 / 110 - losses:+.1f}", "Miss gap": gap}

def show(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True)

def section(pred, line, actual, limit, cut=None):
    v = done.dropna(subset=[pred, line, actual])
    size = (v[pred] - v[line]).abs().round(1)
    st.write("**All graded games with a line**")
    show([summary("All", v, pred, line, actual)])
    st.write(f"**Flagged games ({limit}+)**")
    show([summary(f"{limit}+", v[size >= limit], pred, line, actual)])
    st.write("**By edge size**")
    top = max(limit, 5.5)  # the top row starts at the flag threshold when it is above 5
    groups = [("Under 2.5", size < 2.5), ("2.5 to 3.4", (size >= 2.5) & (size < 3.5)),
              ("3.5 to 4.9", (size >= 3.5) & (size < 5)),
              (f"5 to {top - 0.1:.1f}", (size >= 5) & (size < top)), (f"{top:g} and up", size >= top)]
    if cut and cut > top:  # split the top row again
        groups[-1:] = [(f"{top:g} to {cut - 0.1:.1f}", (size >= top) & (size < cut)), (f"{cut:g} and up", size >= cut)]
    show([summary(n, v[m], pred, line, actual) for n, m in groups])
    st.caption("Units: 1 unit risked per pick at -110. Miss gap: who was closer to the final, and by how many points.")

if done.empty:
    st.info("No graded picks yet.")
else:
    spreads, totals = st.tabs(["Spreads", "Totals"])
    with spreads:
        st.write(f"Winners picked straight up: {(done.pred * done.actual > 0).mean():.0%} of {len(done)}")
        section("pred", "line_margin", "actual", spread_min)
        st.write("**Underdog test: edge under 2.5, total line 145+**")
        v = done.dropna(subset=["pred", "line_margin", "actual", "line_total"])
        diff = v.pred - v.line_margin
        dogs = v[(diff.abs().round(1) < 2.5) & (v.line_total >= 145) & (diff * v.line_margin < 0)]
        new = pd.to_datetime(dogs.start, utc=True, format="mixed") >= pd.Timestamp("2027-01-01", tz="America/Chicago")
        show([summary("All so far", dogs, "pred", "line_margin", "actual"),
              summary("From Jan 1, 2027", dogs[new], "pred", "line_margin", "actual")])
    with totals:
        section("pred_total", "line_total", "actual_total", total_min, cut=9)

st.subheader("SOS test")
test = done.dropna(subset=["pred_sos", "line_margin"]) if "pred_sos" in done else done.iloc[0:0]
if test.empty:
    st.info("No graded SOS picks yet.")
else:
    rows = []
    for name, col in (("Current model", "pred"), ("With SOS", "pred_sos")):
        row_ = summary(name, test, col, "line_margin", "actual")
        row_["Avg miss"] = f"{(test[col] - test.actual).abs().mean():.2f}"
        rows.append(row_)
    st.dataframe(pd.DataFrame(rows).rename(columns={"Edge": "Model"}), hide_index=True)

st.subheader("My track record")
parlays, _ = load_parlays()
if not parlays.empty:
    parlays = picks.grade_parlays(parlays, games)
    n = parlays.result.value_counts()
    st.write(f"Parlays: {n.get('Win', 0)} wins, {n.get('Loss', 0)} losses, {n.get('Pending', 0)} pending, "
             f"{parlays.units.sum():+.2f} units at 1 unit each")
    st.dataframe(pd.DataFrame({
        "Leg 1": [f"{t} {m:+.0f}" for t, m in zip(parlays.team1, parlays.ml1)],
        "Leg 2": [f"{t} {m:+.0f}" for t, m in zip(parlays.team2, parlays.ml2)],
        "Book": parlays.book, "Result": parlays.result, "Units": parlays.units.round(2),
    }).iloc[::-1], hide_index=True)
mine, _ = load_picks()
if mine.empty:
    st.info("No saved picks yet.")
else:
    mine = picks.grade(mine, games)
    for kind in ("Spread", "Total"):
        n = mine[mine.type == kind].result.value_counts()
        st.write(f"{kind}s: {n.get('Win', 0)} wins, {n.get('Loss', 0)} losses, {n.get('Push', 0)} pushes, {n.get('Pending', 0)} pending")
    ml_mine = mine[mine.type == "Moneyline"]
    if len(ml_mine):
        n = ml_mine.result.value_counts()
        units = sum(decimal_odds(p.line) - 1 if p.result == "Win" else -1 if p.result == "Loss" else 0
                    for p in ml_mine.itertuples())
        st.write(f"Moneylines: {n.get('Win', 0)} wins, {n.get('Loss', 0)} losses, {n.get('Pending', 0)} pending, "
                 f"{units:+.2f} units at 1 unit each")
    mine["when"] = pd.to_datetime(mine.start, utc=True, format="mixed")

    eastern = mine.when.dt.tz_convert("America/New_York")
    tbd = eastern.dt.strftime("%H:%M") == "00:00"  # midnight Eastern means the time isn't set
    central = mine.when.dt.tz_convert("America/Chicago")
    mine["date"] = central.dt.strftime("%a %b %d").where(~tbd, eastern.dt.strftime("%a %b %d"))
    mine["time (CT)"] = central.dt.strftime("%I:%M %p").where(~tbd, "TBD")

    # Real clock values, so clicking the column header also puts AM ahead of PM
    mine["clock"] = [None if unset else t.time() for t, unset in zip(central, tbd)]
    mine["day"] = central.dt.date.where(~tbd, eastern.dt.date)
    # Newest day first; within a day, earliest tip first and TBD last
    table = mine.sort_values(["day", "clock"], ascending=[False, True], na_position="last")
    shown = table
    boxes = st.columns(3)
    for box, (column, label) in zip(boxes, [("date", "Date"), ("time (CT)", "Time (CT)"), ("result", "Result")]):
        options = list(table[column].unique())
        if column == "time (CT)":  # clock order, TBD last
            options.sort(key=lambda t: pd.Timestamp.max if t == "TBD" else pd.to_datetime(t, format="%I:%M %p"))
        chosen = box.multiselect(label, options, placeholder="All")
        if chosen:  # nothing chosen means no filter
            shown = shown[shown[column].isin(chosen)]
    st.caption(f"Showing {len(shown)} of {len(table)} picks")
    st.dataframe(shown[["date", "clock", "game", "type", "pick", "result"]], hide_index=True,
                 column_config={"clock": st.column_config.TimeColumn("time (CT)", format="hh:mm A")})
