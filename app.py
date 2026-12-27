import pandas as pd
import streamlit as st
import picks
import sos
from model import predict, win_prob, H2H_WEIGHT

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
    days = st.slider("Days ahead", 1, 14, 7)
    search = st.text_input("Search team").strip().lower()
    order = st.selectbox("Sort by", ["Tip time", "Biggest spread edge", "Biggest total edge"])
    spread_min = st.slider("Spread edge threshold (points)", 2.5, 8.0, 3.5, 0.5)
    total_min = st.slider("Total edge threshold (points)", 2.5, 8.0, 5.0, 0.5)
    only_flagged = st.checkbox("Show only flagged games")

when = pd.to_datetime(games.start, utc=True)
now = pd.Timestamp.now(tz="UTC")
up = games[(when > now) & (when < now + pd.Timedelta(days=days))
           & (games.home.isin(pool) | games.away.isin(pool))].sort_values("start")
if search:
    up = up[up.home.str.lower().str.contains(search, regex=False)
            | up.away.str.lower().str.contains(search, regex=False)]

slate = []
for g in up.itertuples():
    m, t, _ = predict(teams, games, g.home, g.away, g.neutral, weight, start=g.start)
    x = odds[(odds.home == g.home) & (odds.away == g.away) & (odds.kind == "book")]
    s, tot = x.spread.median(), x.total.median()
    se, te = m + s, t - tot  # NaN when there is no line
    if only_flagged and not (abs(se) >= spread_min or abs(te) >= total_min):
        continue
    slate.append((g, s, tot, se, te))
if order != "Tip time":
    i = 3 if order == "Biggest spread edge" else 4
    slate.sort(key=lambda r: -1 if pd.isna(r[i]) else abs(r[i]), reverse=True)

def edge_text(label, side, edge, limit):
    text = f"{label} edge: {side} {abs(edge):.1f}"
    return f":orange-background[**{text}**]" if abs(edge) >= limit else text

show_n = st.session_state.get("show_n", 20)
with st.form("picks_form", border=False):
    chosen_picks = []
    for g, s, tot, se, te in slate[:show_n]:
        r = row(g.home, g.away, g.neutral, g.start)
        tip = pd.Timestamp(g.start).tz_convert("America/Chicago")
        # Midnight Eastern is how an unannounced tip time usually arrives
        clock = "time TBD" if tip.tz_convert("America/New_York").strftime("%H:%M") == "00:00" else tip.strftime("%I:%M %p").lstrip("0")
        with st.container(border=True):
            st.markdown(f"**{r['Game']}**  \n{tip.strftime('%a %b %d')}, {clock}")
            st.markdown(f"Spread: model {r['Model spread']} | book {r['Book spread']}  \n"
                        f"Total: model {r['Model total']} | book {r['Book total']}")
            sp = tp = None
            if not pd.isna(s):
                st.markdown(edge_text("Spread", g.home if se > 0 else g.away, se, spread_min))
                sp = st.radio("Spread pick", ["Home", "Away"], index=None, horizontal=True, key=f"s{g.id}",
                              format_func={"Home": f"{g.home} {s:+.1f}", "Away": f"{g.away} {-s:+.1f}"}.get)
            if not pd.isna(tot):
                st.markdown(edge_text("Total", "Over" if te > 0 else "Under", te, total_min))
                tp = st.radio("Total pick", ["Over", "Under"], index=None, horizontal=True, key=f"t{g.id}",
                              format_func={v: f"{v} {tot:.1f}" for v in ("Over", "Under")}.get)
            if pd.isna(s) and pd.isna(tot):
                st.caption("No book line yet")
            with st.popover("Details"):
                st.write(f"SOS test spread: {r['SOS test spread']}")
                st.write(f"Market spread: {r['Market spread']}, total: {r['Market total']}")
                st.write(f"Home win chance: {r['Home win']}")
            chosen_picks.append((g, r["Game"], s, tot, sp, tp))
    if not slate:
        st.write("No games match these filters.")
    code = st.text_input("Passcode", type="password")
    submitted = st.form_submit_button("Save picks", type="primary", use_container_width=True)

if len(slate) > show_n and st.button(f"Show more games ({len(slate) - show_n} left)", use_container_width=True):
    st.session_state["show_n"] = show_n + 20
    st.rerun()

if submitted:
    new = []
    for g, game, s, tot, sp, tp in chosen_picks:
        for kind, side, line in (("Spread", sp, s), ("Total", tp, tot)):
            if side is None:
                continue
            if kind == "Spread":
                label = f"{g.home} {line:+.1f}" if side == "Home" else f"{g.away} {-line:+.1f}"
            else:
                label = f"{side} {line:.1f}"
            new.append({"id": g.id, "start": g.start, "game": game, "type": kind, "pick": label,
                        "side": side, "line": line, "saved_at": pd.Timestamp.now(tz="UTC").isoformat()})
    if code != st.secrets["PASSCODE"]:
        st.error("Wrong passcode.")
    elif not new:
        st.warning("No picks selected.")
    else:
        st.success(f"Saved {picks.save(new)} picks.")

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

def section(pred, line, actual, limit):
    v = done.dropna(subset=[pred, line, actual])
    size = (v[pred] - v[line]).abs().round(1)
    st.write("**All graded games with a line**")
    show([summary("All", v, pred, line, actual)])
    st.write(f"**Flagged games ({limit}+)**")
    show([summary(f"{limit}+", v[size >= limit], pred, line, actual)])
    st.write("**By edge size**")
    groups = [("Under 2.5", size < 2.5), ("2.5 to 3.4", (size >= 2.5) & (size < 3.5)),
              ("3.5 to 4.9", (size >= 3.5) & (size < 5)), ("5 and up", size >= 5)]
    show([summary(n, v[m], pred, line, actual) for n, m in groups])
    st.caption("Units: 1 unit risked per pick at -110. Miss gap: who was closer to the final, and by how many points.")

if done.empty:
    st.info("No graded picks yet.")
else:
    spreads, totals = st.tabs(["Spreads", "Totals"])
    with spreads:
        st.write(f"Winners picked straight up: {(done.pred * done.actual > 0).mean():.0%} of {len(done)}")
        section("pred", "line_margin", "actual", spread_min)
    with totals:
        section("pred_total", "line_total", "actual_total", total_min)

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
mine, _ = picks.load()
if mine.empty:
    st.info("No saved picks yet.")
else:
    mine = picks.grade(mine, games)
    for kind in ("Spread", "Total"):
        n = mine[mine.type == kind].result.value_counts()
        st.write(f"{kind}s: {n.get('Win', 0)} wins, {n.get('Loss', 0)} losses, {n.get('Push', 0)} pushes, {n.get('Pending', 0)} pending")
    st.dataframe(mine.sort_values("start", ascending=False)[["game", "type", "pick", "result"]], hide_index=True)
