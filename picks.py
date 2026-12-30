"""Your picks, saved to my_picks.csv in the GitHub repository."""
import base64
import io
import pandas as pd
import requests
import streamlit as st

COLS = ["id", "start", "game", "type", "pick", "side", "line", "saved_at"]

def _call(method, path="my_picks.csv", **kw):
    url = f"https://api.github.com/repos/{st.secrets['GITHUB_REPO']}/contents/{path}"
    head = {"Authorization": f"Bearer {st.secrets['GITHUB_TOKEN']}"}
    return requests.request(method, url, headers=head, timeout=30, **kw)

def load():
    r = _call("GET")
    if r.status_code == 404:
        return pd.DataFrame(columns=COLS), None
    r.raise_for_status()
    text = base64.b64decode(r.json()["content"]).decode()
    return pd.read_csv(io.StringIO(text)), r.json()["sha"]

def save(new):
    old, sha = load()
    now = pd.Timestamp.now(tz="UTC")
    new = [p for p in new if pd.Timestamp(p["start"]) > now]  # no picks after tip-off
    if not new:
        return 0
    both = pd.DataFrame(new) if old.empty else pd.concat([old, pd.DataFrame(new)])
    both = both.drop_duplicates(["id", "type"], keep="last")
    body = {"message": "Save picks", "content": base64.b64encode(both.to_csv(index=False).encode()).decode()}
    if sha:
        body["sha"] = sha
    _call("PUT", json=body).raise_for_status()
    return len(new)

def load_parlays():
    r = _call("GET", "parlays.csv")
    if r.status_code == 404:
        return pd.DataFrame(), None
    r.raise_for_status()
    text = base64.b64decode(r.json()["content"]).decode()
    return pd.read_csv(io.StringIO(text)), r.json()["sha"]

def save_parlay(row):
    now = pd.Timestamp.now(tz="UTC")
    if min(pd.Timestamp(row["start1"]), pd.Timestamp(row["start2"])) <= now:
        return False  # no parlays after either tip-off
    old, sha = load_parlays()
    both = pd.concat([old, pd.DataFrame([row])])
    both = both.drop_duplicates(["id1", "side1", "id2", "side2"], keep="last")
    body = {"message": "Save parlay", "content": base64.b64encode(both.to_csv(index=False).encode()).decode()}
    if sha:
        body["sha"] = sha
    _call("PUT", "parlays.csv", json=body).raise_for_status()
    return True

def grade_parlays(mine, games):
    """Loss if either leg loses, Win if both win. Units assume 1 staked."""
    g = games.set_index("id")

    def leg(game_id, side):
        if game_id not in g.index or g.loc[game_id, "status"] != "final":
            return "Pending"
        home_won = g.loc[game_id, "home_points"] > g.loc[game_id, "away_points"]
        return "Win" if home_won == (side == "Home") else "Loss"

    results, units = [], []
    for p in mine.itertuples():
        legs = [leg(p.id1, p.side1), leg(p.id2, p.side2)]
        result = "Loss" if "Loss" in legs else "Win" if legs == ["Win", "Win"] else "Pending"
        results.append(result)
        units.append(p.payout - 1 if result == "Win" else -1.0 if result == "Loss" else 0.0)
    return mine.assign(result=results, units=units)

def grade(mine, games):
    g = games.set_index("id")
    results = []
    for p in mine.itertuples():
        result = "Pending"
        if p.id in g.index and g.loc[p.id, "status"] == "final":
            h, a = g.loc[p.id, "home_points"], g.loc[p.id, "away_points"]
            if p.type == "Spread":
                diff = (h - a + p.line) * (1 if p.side == "Home" else -1)
            elif p.type == "Moneyline":  # line holds the price; only the winner matters
                diff = (h - a) * (1 if p.side == "Home" else -1)
            else:
                diff = (h + a - p.line) * (1 if p.side == "Over" else -1)
            result = "Win" if diff > 0 else "Loss" if diff < 0 else "Push"
        results.append(result)
    return mine.assign(result=results)
