"""Battery page: docs/index.html, four tabs (Tomorrow, Track record, Backtest, Method), and docs/desk.json. Runs daily."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from battery import MOST, SETUP, allowed, battery_schedule
from costs import FEE, WEAR, cost_of, costs
from data import live_only, load_all, load_live, wide
from opportunity.opportunity import PRODUCTS, plan
from risk import error_matrix, error_scenarios, ewma_vol, has_history, tail_stats
from risk_view import promise_strip, trade_chart

ACCENT, GREEN, RED, TEAL = "#c0800c", "#15803d", "#b91c1c", "#1c7fb0"
INK, GREY, LINE, GRID, BEIGE = "#1c1917", "#78716c", "#e7e5e4", "#f0ece8", "#d6d3d1"
AQUA = "#9a5b06"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
# github icon
CODE_ICON = ('<svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="'
             'M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
             '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 '
             '1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
             '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 '
             '2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 '
             '2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 '
             '.21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8"/></svg>')
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"
REPO = "https://github.com/jacobazu/dk1-battery-trade"
LIMITS = "https://en.energinet.dk/media/fm1pgsez/prequalification-of-units-and-agggegated-portfolios-november-2025.pdf"
LAUNCH = pd.Timestamp("2026-10-13")  # first day traded on a live forecast
COSTS = costs()
# one colour per strategy, everywhere on the page
COL = {"day-ahead only": ACCENT, "energinet only": TEAL, "hands-off": GREEN, "perfect foresight": BEIGE}
NAME = {"day-ahead only": "Day-ahead only", "energinet only": "Reserves only", "hands-off": "Mix",
        "perfect foresight": "Perfect foresight"}
SPLIT = {"FCR": "#42a574", "aFRR up": "#99321e", "mFRR up": INK, "sell": ACCENT, "buy": TEAL, "idle": LINE}
TICKS = dict(tickvals=list(range(0, 25, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 25, 3)])


def eur(x):
    return "–" if pd.isna(x) else f"{'-' if x < -0.5 else ''}{abs(x):,.0f} €"


def pct(x):
    return "–" if pd.isna(x) else f"{x:.0%}"


def windows(mask):
    """runs of hours where mask is true, as (first hour, end hour)"""
    out, start = [], None
    for h, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = h
        if not m and start is not None:
            out.append((start, h))
            start = None
    return out


def hours(ws):
    return ", ".join(f"{a:02d}-{b:02d}" for a, b in ws) or "none"


def battery_fill(q):
    eff = np.sqrt(SETUP["eff_rt"])
    return np.concatenate([[0], np.cumsum(np.where(q < 0, -q * eff, -q / eff))])


def style(fig, height, top=10, hover="x unified", legend_top=False):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=top, b=10), font=dict(family=FONT, color=GREY, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode=hover,
        legend=dict(orientation="h", x=0, y=1, yanchor="bottom", font=dict(color=INK)) if legend_top else
        dict(orientation="h", x=0, y=-0.15, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e7e5e4", font=dict(color=INK, family=FONT)))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, color=GREY)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BEIGE, color=GREY)
    return fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displayModeBar=False, responsive=True))


def kpi(label, value, sub, accent):
    return (f"<div class='card kpi'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value' style='color:{accent}'>{value}</div><div class='kpi-sub'>{sub}</div></div>")


def card(title, body):
    return f"<div class='card'><div class='card-title'>{title}</div>{body}</div>"


def stats(v):
    """€ a day, days with a profit, deepest drawdown and sharpe of a daily series"""
    v = pd.Series(v).dropna()
    pnl = v.cumsum().to_numpy()
    return {"days": len(v), "a day": v.mean(), "total": v.sum(), "profit days": (v > 0).mean(),
            "drawdown": (pnl - np.maximum.accumulate(np.r_[0, pnl])[1:]).min() if len(v) else np.nan,
            "sharpe": v.mean() / v.std() * np.sqrt(365) if len(v) > 2 and v.std() > 0 else np.nan}


def stats_table(rows, share=True):
    head = ("<tr><th></th><th class='n'>Days</th><th class='n'>€ a day</th><th class='n'>In total</th>"
            "<th class='n'>Days with a profit</th><th class='n'>Deepest drawdown</th><th class='n'>Sharpe</th>"
            + ("<th class='n'>Of perfect foresight</th>" if share else "") + "</tr>")
    body = ""
    for name, c, s, sh in rows:
        sharpe = "–" if pd.isna(s["sharpe"]) else f"{s['sharpe']:.1f}"
        body += (f"<tr><td><span class='dot' style='background:{c}'></span>{name}</td><td class='n'>{s['days']}</td>"
                 f"<td class='n'><b>{eur(s['a day'])}</b></td><td class='n'>{eur(s['total'])}</td>"
                 f"<td class='n'>{pct(s['profit days'])}</td><td class='n'>{eur(s['drawdown'])}</td>"
                 f"<td class='n'>{sharpe}</td>" + (f"<td class='n'>{pct(sh)}</td>" if share else "") + "</tr>")
    return f"<table>{head}{body}</table>"


# ---------------------------------------------------------------- day-ahead only, live since 13 oct

def trader_days():
    """every day with a forecast: the day-ahead plan on the ensemble, its risk and what it earned. risk: past days'
    forecast errors, scaled by an ewma of their size, run through the plan (risk.py)"""
    fc = load_all()
    source = fc.groupby("date")["source"].first()
    dates, E = error_matrix(fc, "ensemble")
    sig = ewma_vol(E)
    F, A = wide(fc, "ensemble"), wide(fc, "actual")
    rows = []
    for i, d in enumerate(dates):
        if np.isnan(F[i]).any():
            continue
        f, a = F[i], A[i]
        q = battery_schedule(f, costs=COSTS)
        cost = cost_of(q, COSTS)
        known = not np.isnan(a).any()
        qp = battery_schedule(a, costs=COSTS) if known else None
        S = error_scenarios(dates, E, sig, i) if has_history(dates, E, i) else None
        rows.append({"date": pd.Timestamp(d), "planned": f @ q - cost, "cost": cost,
                     "floor": tail_stats(f @ q + S @ q - cost)["floor"] if S is not None else np.nan,
                     "earned": a @ q - cost if known else np.nan,
                     "perfect": a @ qp - cost_of(qp, COSTS) if known else np.nan, "q": q, "f": f, "S": S,
                     "actual": a if known else None,
                     "kind": "backfill" if source.get(pd.Timestamp(d)) == "backfill" else "live"})
    return pd.DataFrame(rows)


tr = trader_days()
latest = tr["date"].max()
tr_live = live_only(tr, LAUNCH)   # backfilled days (16 oct) stay out of every live number
tr_bt = tr[tr["date"] < LAUNCH].dropna(subset=["earned"])


# ---------------------------------------------------------------- hands-off, live since 15 nov

def both(name):
    """a live file and its backfill, read apart: kind live or backfill"""
    fs = [pd.read_csv(f"opportunity/{name}{tail}.csv", parse_dates=["date"]).assign(kind=kind)
          for tail, kind in (("", "live"), ("_backfill", "backfill")) if Path(f"opportunity/{name}{tail}.csv").exists()]
    return pd.concat(fs, ignore_index=True) if fs else None


caps, scored = both("live_capacity"), both("live_scored")
if caps is not None and "remake" in caps:   # a live day made again later stays live; the remake isn't shown
    caps = caps[caps["remake"].fillna(False).astype(bool) == False]  # noqa: E712
if scored is not None:
    scored = scored.assign(remake=scored["remake"].fillna(False).astype(bool) if "remake" in scored else False)
    scored = scored[~scored["remake"]].sort_values("date")
ho_live = scored[scored["kind"] == "live"] if scored is not None else pd.DataFrame()
ho_bf = scored[scored["kind"] == "backfill"] if scored is not None else pd.DataFrame()


def split_days(caps):
    """each saved day: capacity (saved before the auctions) and the day-ahead plan in what is left, on the saved
    price forecast, the same plan live.py scores. a day whose forecast isn't out yet has no plan"""
    lv = load_live(caps["date"].min() - pd.Timedelta(days=1))
    try:   # days the price repo later moved to its backfill file (16 oct)
        bf = load_live(caps["date"].min() - pd.Timedelta(days=1), "forecasts_backfill.csv")
        lv = pd.concat([lv, bf[~bf["date"].isin(set(lv["date"]))]])
    except (FileNotFoundError, OSError):
        pass
    out = {}
    for d, g in caps.groupby("date"):
        cap = allowed(g.sort_values("hour")[PRODUCTS])
        f = lv[lv.date == d].sort_values("hour")
        q = soc = None
        if len(f) == 24 and f.ensemble.notna().all():
            q, _, soc = plan(f.ensemble.to_numpy(), None, fix=cap, soc=True)
            q = np.where(np.abs(q) < 1e-6, 0, q)
        miss = g["missing"].dropna() if "missing" in g else pd.Series(dtype=str)
        out[d] = {"cap": cap, "q": q, "soc": soc, "missing": miss.iloc[0] if len(miss) else "",
                  "backfill": g["kind"].iloc[0] == "backfill"}
    return out


def day_chart(x):
    """one day's 1 MW hour by hour: held for energinet, sold, bought; and the charge"""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    h = list(range(24))
    for i, k in enumerate(PRODUCTS):
        fig.add_trace(go.Bar(x=h, y=x["cap"][:, i], name=f"held: {k}", marker_color=SPLIT[k],
                             hovertemplate=f"{k} %{{y:.2f}} MW<extra></extra>"), 1, 1)
    if x["q"] is not None:
        fig.add_trace(go.Bar(x=h, y=np.clip(x["q"], 0, None), name="sell day-ahead", marker_color=SPLIT["sell"],
                             hovertemplate="sell %{y:.2f} MW<extra></extra>"), 1, 1)
        fig.add_trace(go.Bar(x=h, y=np.clip(x["q"], None, 0), name="buy day-ahead", marker_color=SPLIT["buy"],
                             hovertemplate="buy %{y:.2f} MW<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=[-0.5] + [i + 0.5 for i in h], y=x["soc"], mode="lines", line=dict(color=GREY, width=2),
                                 fill="tozeroy", fillcolor="rgba(120,113,108,0.12)", name="stored",
                                 hovertemplate="stored %{y:.2f} MWh<extra></extra>"), 2, 1)
    fig.update_layout(barmode="relative", bargap=0.12)
    fig.update_yaxes(range=[-1.05, 1.05], ticksuffix=" MW", row=1, col=1)
    fig.update_yaxes(range=[0, SETUP["cap_mwh"] * 1.05], ticksuffix=" MWh", row=2, col=1)
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=[f"{v:02d}:00" for v in range(0, 24, 3)], row=2, col=1)
    return style(fig, 420)


_REAL = {}


def real_prices():
    """real hourly reserve prices (store.py) and day-ahead prices, by date: {date: (24 x 3, 24)}; empty if not there"""
    if not _REAL:
        try:
            import store
            from data import live_prices
            r = store.reserve_prices(LAUNCH.strftime("%Y-%m-%d"))
            p = live_prices()
            pr = {d: g.set_index("hour")["price"].reindex(range(24)).to_numpy(float) for d, g in p.groupby("date")}
            for d, g in r.groupby("date"):
                if d in pr:
                    _REAL[d] = (g.set_index("hour").reindex(range(24))[PRODUCTS].to_numpy(float), pr[d])
        except Exception as e:
            print("hourly earnings skipped:", e)
    return _REAL


def hour_parts(d, x, total=None, cap_part=None):
    """per hour: reserve income and the day-ahead trade (MWh, price, € after fee and wear); None without real prices.
    with the saved day given, the hours add up to it"""
    rp = real_prices().get(d)
    if rp is None:
        return None
    r, p = rp
    q = x["q"] if x.get("q") is not None else np.zeros(24)
    trade = np.nan_to_num(q * p - COSTS["buy"] * np.abs(q) - (COSTS["sell"] - COSTS["buy"]) * np.clip(q, 0, None))
    res = np.nansum(np.clip(x["cap"], 0, None) * r, axis=1)
    if total is not None and not pd.isna(total):
        if cap_part is not None and not pd.isna(cap_part) and res.sum() > 0:
            res = res * cap_part / res.sum()
        rest = total - res.sum() - trade.sum()
        if np.abs(q).sum() > 0:
            trade = trade + rest * np.abs(q) / np.abs(q).sum()
        elif res.sum() > 0:
            res = res + rest * res / res.sum()
    return res, q, p, trade


def days_strip(days, paid, cap_paid=None):
    """every day as a row of 24 hours, coloured by what most of the 1 MW did. a smaller day-ahead trade in an hour
    that went to a reserve gets a triangle, up for a sale, down for a buy"""
    keys = list(SPLIT)
    names, z, txt, sells, buys = [], [], [], ([], []), ([], [])
    for d in pd.date_range(min(days), max(days))[::-1]:
        if d not in days:   # nothing saved that morning
            names.append(f"{d:%a %d %b}   not saved"); z.append([None] * 24); txt.append([f"{d:%a %d %b}: nothing saved"] * 24)
            continue
        x = days[d]
        q = x["q"] if x["q"] is not None else np.zeros(24)
        parts = np.column_stack([x["cap"], np.clip(q, 0, None), np.clip(-q, 0, None)])
        top = np.where(parts.max(axis=1) < 0.05, 5, parts.argmax(axis=1))
        s = paid.get(d)
        name = f"{d:%a %d %b}   " + (eur(s) if s is not None else "not paid yet")
        names.append(name)
        z.append(top.tolist())
        hp = hour_parts(d, x, s, (cap_paid or {}).get(d))

        def money(h):
            if hp is None:
                return ""
            res, qq, pp, tr = hp
            out = f"<br>earned {eur(res[h] + np.nan_to_num(tr[h]))} this hour"
            if abs(qq[h]) >= 0.01 and not np.isnan(pp[h]):
                word = "sold" if qq[h] > 0 else "bought"
                out += (f"<br>reserves {eur(res[h])}, {word} {abs(qq[h]):.2f} MWh at {pp[h]:,.0f} €/MWh: "
                        f"{'+' if tr[h] >= 0 else ''}{eur(tr[h])}")
            return out
        txt.append([f"{d:%a %d %b} {h:02d}:00<br>"
                    + (", ".join(f"{k} {v:.2f} MW" for k, v in zip(keys[:5], parts[h]) if v >= 0.01) or "idle")
                    + money(h) for h in range(24)])
        for h in range(24):
            if top[h] in (3, 4):   # the trade already has the hour's colour
                continue
            if q[h] >= 0.05:
                sells[0].append(h); sells[1].append(name)
            elif q[h] <= -0.05:
                buys[0].append(h); buys[1].append(name)
    n = len(keys)
    scale = [[s, SPLIT[keys[i]]] for i in range(n) for s in (i / n, (i + 1) / n)]
    fig = go.Figure(go.Heatmap(z=z, y=names, x=list(range(24)), text=txt, zmin=-0.5, zmax=n - 0.5, colorscale=scale,
                               showscale=False, xgap=2, ygap=4, hovertemplate="%{text}<extra></extra>"))
    for k in keys:   # legend
        fig.add_trace(go.Bar(x=[None], y=[None], name=k, marker_color=SPLIT[k], showlegend=True))
    for (hx, hy), sym, k, label in [(sells, "triangle-up", "sell", "smaller sale"),
                                     (buys, "triangle-down", "buy", "smaller buy")]:
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="markers", name=label, hoverinfo="skip",
                                 marker=dict(symbol=sym, size=9, color=SPLIT[k], line=dict(color="#ffffff", width=1))))
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=[f"{v:02d}:00" for v in range(0, 24, 3)])
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", color=INK)
    return style(fig, 110 + 30 * len(names), top=40, hover="closest", legend_top=True)


days = split_days(caps) if caps is not None and len(caps) else {}


# ---------------------------------------------------------------- overview

ABOUT = {"day-ahead only": ("Day-ahead", "Trades the day-ahead market on my price forecast."),
         "energinet only": ("Reserves", "Held ready for Energinet in yesterday's best-paying reserve."),
         "hands-off": ("Mix", "Reserves where they pay, day-ahead in the rest.")}


def changes(n=3):
    """latest lines of CHANGELOG.md as (date, text)"""
    f = Path("CHANGELOG.md")
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.startswith("- ") and ": " in line:
            d, t = line[2:].split(": ", 1)
            out.append((d, t))
    return out[:n]


def overview_tab(tabs):
    series, idx, pf = live_series()
    rows = ""
    for k, (tab, line) in ABOUT.items():
        v = series[k]
        best = pf[k] if k in pf else pd.Series(np.nan, index=idx)
        both = v.notna() & best.notna()
        share = v[both].sum() / best[both].sum() if both.any() else np.nan
        fig = go.Figure(go.Scatter(x=idx, y=v.fillna(0).cumsum(), mode="lines", line=dict(color=COL[k], width=2),
                                   hoverinfo="skip"))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, rangemode="tozero")
        spark = style(fig, 60, top=4, hover=False)
        act = activations(ACT[k]).reindex(idx) if k in ACT else pd.Series(dtype=float)
        with_act = f", {eur((v + act.fillna(0)).mean())} with activations" if act.notna().any() else ""
        rows += (f"<a class='row' href='#tab-t{list(tabs).index(tab)}'><div><b style='color:{COL[k]}'>{NAME[k]}</b>"
                 f"<p>{line}</p></div><div class='n'><b>{eur(v.mean())}</b><span>a day{with_act}</span></div>"
                 f"<div class='n'><b>{pct(share)}</b><span>of perfect foresight</span></div>"
                 f"<div class='spark'>{spark}</div></a>")
    return f"""<div class='intro'>
<p>A simulated 1 MW / 2 MWh battery in western Denmark, run three ways on the same days since {LAUNCH:%d %b %Y}.</p>
</div>
<div class='rows'>{rows}</div>
<div class='log'><h3>Changes</h3>
{"".join(f"<div><span>{d}</span>{t}</div>" for d, t in changes())}
<a href='{REPO}/src/branch/main/CHANGELOG.md'>all changes</a></div>"""


# ---------------------------------------------------------------- tab 1: day-ahead

DAY = pd.Timedelta(days=1)
NOTE = ("<p class='note'>Paper trading.{}</p>")


def no_forecast():
    now_dk = pd.Timestamp.now(tz="Europe/Copenhagen")
    tomorrow = now_dk.normalize().tz_localize(None) + DAY
    if latest >= tomorrow:
        return ""
    return (f"<p class='pill red'>No price forecast for {tomorrow:%a %d %b} yet"
            f"{', it comes about 10:30' if now_dk.hour < 12 else ''}.</p>")


def dayahead_tab():
    nxt = tr.iloc[-1]
    f, q, S = nxt["f"], np.where(np.abs(nxt["q"]) < 1e-6, 0, nxt["q"]), nxt["S"]
    fig, L = trade_chart(f, q, S, nxt["cost"], "ensemble", windows)
    if nxt["actual"] is not None:   # once nord pool has published the day's prices, they go on top
        fig.add_trace(go.Scatter(x=np.arange(24) + 0.5, y=nxt["actual"], mode="markers", name="Real price",
                                 marker=dict(size=7, color="#ffffff", line=dict(color=INK, width=1.8)),
                                 hovertemplate="Real %{y:.0f} €/MWh<extra></extra>"), row=1, col=1)
    fig.update_layout(legend=dict(y=-0.08))
    risk_chart = style(fig, 440, top=30)
    fill = go.Figure()
    real = nxt["actual"] is not None
    px = nxt["actual"] if real else f
    tips = []
    for h in range(24):
        if abs(q[h]) < 1e-6:
            tips.append("no trade")
            continue
        money = q[h] * px[h] - COSTS["buy"] * abs(q[h]) - (COSTS["sell"] - COSTS["buy"]) * max(q[h], 0)
        word = "sold" if q[h] > 0 else "bought"
        tips.append(f"{h:02d}:00 {word} {abs(q[h]):.2f} MWh at {px[h]:,.0f} €/MWh<br>"
                    f"{'+' if money >= 0 else ''}{eur(money)} after fee and wear"
                    + ("" if real else " (forecast price)"))
    fill.add_trace(go.Bar(x=np.arange(24) + 0.5, y=q, marker=dict(color=np.where(q < 0, TEAL, ACCENT)), width=0.6,
                          showlegend=False, text=tips, textposition="none", hovertemplate="%{text}<extra></extra>"))
    fill.add_trace(go.Scatter(x=np.arange(25), y=battery_fill(q), mode="lines", line=dict(color=GREY, width=2),
                              name="Stored", hovertemplate="Stored %{y:.2f} MWh<extra></extra>"))
    fill.update_xaxes(range=[0, 24], **TICKS)
    fill.update_yaxes(ticksuffix=" MWh", range=[-1.2, 2.2])
    loss = float((L["profit"] < 0).mean())
    earned = (f"<div><span>at the real prices</span><b style='color:{GREEN if nxt['earned'] >= 0 else RED}'>"
              f"{eur(nxt['earned'])}</b></div>" if not pd.isna(nxt["earned"]) else "")
    recent = tr_live.tail(30).rename(columns={"planned": "expected", "earned": "realized"})
    k = int((recent["realized"] < recent["floor"]).sum())
    big = (f"<div class='big'><div><span>expected</span><b>{eur(nxt['planned'])}</b></div>"
           f"<div><span>bad day (1 in 20)</span><b style='color:{RED}'>{eur(nxt['floor'])}</b></div>"
           f"<div><span>chance of a loss</span><b>{'<1%' if loss < 0.005 else f'{loss:.0%}'}</b></div>"
           f"<div><span>buy</span><b>{hours(windows(q < 0))}</b></div><div><span>sell</span><b>{hours(windows(q > 0))}</b></div>"
           f"{earned}<div class='strip'><span>last {len(recent)} days, {k} below the bad day</span>{promise_strip(recent)}</div>"
           f"</div>")

    # track record since 13 oct
    fig = go.Figure()
    x = [LAUNCH - DAY] + list(tr_live["date"])
    fig.add_trace(go.Scatter(x=x, y=[0] + list(tr_live["perfect"].cumsum()), mode="lines", name="Perfect foresight",
                             line=dict(color=BEIGE, width=2, dash="dot"), hovertemplate="%{y:,.0f} €"))
    fig.add_trace(go.Scatter(x=x, y=[0] + list(tr_live["earned"].cumsum()), mode="lines+markers", name="Day-ahead only",
                             line=dict(color=COL["day-ahead only"], width=2.5), marker=dict(size=5),
                             hovertemplate="%{y:,.0f} €"))
    fig.update_yaxes(ticksuffix=" €", tickformat=",.0f", rangemode="tozero")
    fig.update_xaxes(tickformat="%d %b")
    s_tr = stats(tr_live.set_index("date")["earned"])
    share = tr_live["earned"].sum() / tr_live["perfect"].sum()
    below = int((tr_live["earned"] < tr_live["floor"]).sum())
    return f"""{no_forecast()}
{card(f"Plan for {nxt['date']:%A %d %b}", big + risk_chart + style(fill, 200, hover="closest"))}
<div class='kpis'>
{kpi("Since 13 Oct", eur(s_tr['total']), f"{eur(s_tr['a day'])} a day, {s_tr['days']} days", COL["day-ahead only"])}
{kpi("Of perfect foresight", pct(share), f"backtest {pct(tr_bt['earned'].sum() / tr_bt['perfect'].sum())}", GREY)}
{kpi("Below its bad day", f"{below} of {len(tr_live)}", "aim 1 in 20", RED)}
{kpi("Deepest drawdown", eur(s_tr['drawdown']), f"{pct(s_tr['profit days'])} of days with a profit", GREY)}
</div>
{card("Track record, added up after fees and wear", style(fig, 340))}
{NOTE.format("")}"""


# ---------------------------------------------------------------- tab 2: reserves only

def read_pair(folder, name):
    """a live file and its backfill, read apart: kind live or backfill"""
    fs = [pd.read_csv(f"{folder}/{name}{tail}.csv", parse_dates=["date"]).assign(kind=kind)
          for tail, kind in (("", "live"), ("_backfill", "backfill")) if Path(f"{folder}/{name}{tail}.csv").exists()]
    return pd.concat(fs, ignore_index=True).sort_values("date") if fs else pd.DataFrame()


def reserves_tab():
    ch, sc = read_pair("reserves_only", "live_choice"), read_pair("reserves_only", "live_scored")
    if ch.empty:
        return "<p class='note'>Starts with the first morning saved.</p>"
    parts = []
    nxt = ch.iloc[-1]
    paid_y = {k: nxt[f"{k} yesterday"] * MOST[k] for k in PRODUCTS}
    mw = MOST[nxt["reserve"]]
    fig = go.Figure(go.Bar(x=PRODUCTS, y=[paid_y[k] for k in PRODUCTS], width=0.5,
                           marker_color=[SPLIT[k] if k == nxt["reserve"] else LINE for k in PRODUCTS],
                           text=[eur(v) for v in paid_y.values()], textposition="outside", cliponaxis=False,
                           customdata=[MOST[k] for k in PRODUCTS],
                           hovertemplate="%{x}: %{y:,.0f} € for %{customdata:.1f} MW all day<extra></extra>"))
    fig.update_yaxes(ticksuffix=" €")
    day_paid = sc.loc[sc["date"] == nxt["date"], "paid"] if len(sc) else pd.Series(dtype=float)
    real = (f"<div><span>at the real prices</span><b style='color:{GREEN}'>{eur(day_paid.iloc[0])}</b></div>"
            if len(day_paid) else "")
    big = (f"<div class='big'><div><span>held for Energinet</span><b>{nxt['reserve']}</b></div>"
           f"<div><span>{mw:g} MW, every hour</span><b>{24 * mw:g} MW-hours</b></div>"
           f"<div><span>paid yesterday</span><b>{eur(paid_y[nxt['reserve']])}</b></div>{real}</div>")
    parts.append(card(f"Plan for {nxt['date']:%A %d %b}", big + style(fig, 240, hover="closest")
                      + "<p class='note'>Chosen before Energinet's 07:30 auctions: the reserve that would have paid the "
                        "battery most the day before.</p>"))

    if len(sc):
        fig = go.Figure(go.Scatter(x=[sc["date"].min() - DAY] + list(sc["date"]), y=[0] + list(sc["paid"].cumsum()),
                                   mode="lines+markers", name="Reserves only", line=dict(color=COL["energinet only"], width=2.5),
                                   marker=dict(size=5),
                                   hovertemplate="%{y:,.0f} €"))
        da = tr_live.set_index("date")["earned"].reindex(sc["date"])
        fig.add_trace(go.Scatter(x=[sc["date"].min() - DAY] + list(sc["date"]), y=[0] + list(da.fillna(0).cumsum()),
                                 mode="lines", name="Day-ahead only, same days", line=dict(color=COL["day-ahead only"], width=1.5),
                                 hovertemplate="%{y:,.0f} €"))
        fig.update_yaxes(ticksuffix=" €", tickformat=",.0f", rangemode="tozero")
        fig.update_xaxes(tickformat="%d %b")
        bars = go.Figure()
        for k in PRODUCTS:
            g = sc[sc["reserve"] == k]
            bars.add_trace(go.Bar(x=g["date"], y=g["paid"], name=k, marker_color=SPLIT[k],
                                  hovertemplate="%{x|%d %b}: %{y:,.0f} €<extra>" + k + "</extra>"))
        bars.update_layout(barmode="stack", bargap=0.2)
        bars.update_yaxes(ticksuffix=" €")
        bars.update_xaxes(tickformat="%d %b")
        lv, bf = sc[sc["kind"] == "live"], sc[sc["kind"] == "backfill"]
        rows = []
        if len(lv):
            rows.append((f"Live, since {lv['date'].min():%d %b}", COL["energinet only"], stats(lv.set_index("date")["paid"]), np.nan))
        if len(bf):
            rows.append(("Made afterwards", BEIGE, stats(bf.set_index("date")["paid"]), np.nan))
        s_lv = stats(lv.set_index("date")["paid"]) if len(lv) else None
        parts.append(f"""<div class='kpis'>
{kpi(f"Live since {lv['date'].min():%d %b}" if len(lv) else "Live", eur(s_lv['total']) if s_lv else "–",
     f"{eur(s_lv['a day'])} a day, {s_lv['days']} day{'' if s_lv['days'] == 1 else 's'}" if s_lv else f"first live day {ch['date'].max() + DAY:%d %b}", COL["energinet only"])}
{kpi("Made afterwards", eur(bf['paid'].mean()) if len(bf) else "–", f"a day, {len(bf)} days", GREY)}
{act_kpi("reserves only", sc.set_index("date")["paid"])}
</div>""")
        held = {}
        for r in ch.itertuples():
            cap = np.zeros((24, 3)); cap[:, PRODUCTS.index(r.reserve)] = MOST[r.reserve]
            held[r.date] = {"cap": cap, "q": None, "backfill": r.kind == "backfill"}
        parts.insert(1, card("What the battery did, every day", days_strip(held, dict(zip(sc["date"], sc["paid"])))))
        parts.append(card("Track record, added up", style(fig, 340)))
        parts.append(card("Each day, by the reserve held", style(bars, 260)))
        parts.append(card("Live and made afterwards", stats_table(rows, share=False)))
    parts.append(NOTE.format(" Paid the capacity price; energy from activations is on the P&L tab, apart. Days made "
                             "afterwards use only what was known each morning and are kept in their own file."))
    return "".join(parts)


# ---------------------------------------------------------------- tab 3: the mix

def reserve_income(d, cap):
    """what the capacity held on day d is paid, once energinet's auction prices are out (store.py); nan if not"""
    try:
        import store
        r = store.reserve_prices(d.strftime("%Y-%m-%d"))
        r = r[r["date"] == d].set_index("hour").reindex(range(24))[PRODUCTS].to_numpy(float)
        return float(np.nansum(cap * r)) if not np.isnan(r).all() else np.nan
    except Exception:
        return np.nan


def mix_risk(d, x):
    """day d of the mix: its trades' scenarios (same errors as day-ahead only) plus the known reserve income"""
    row = tr[tr["date"] == d]
    if x["q"] is None or row.empty or row.iloc[0]["S"] is None:
        return None
    row = row.iloc[0]
    q, f, S = x["q"], row["f"], row["S"]
    paid = scored.set_index("date")["capacity part"].get(d) if scored is not None else None
    cap_income = paid if paid is not None and not pd.isna(paid) else reserve_income(d, x["cap"])
    return {"q": q, "f": f, "S": S, "cost": cost_of(q, COSTS), "cap": 0.0 if pd.isna(cap_income) else cap_income,
            "known": not pd.isna(cap_income), "actual": row["actual"]}


def mix_tab():
    parts = [no_forecast()]
    if days:
        d = max(days); x = days[d]
        held = x["cap"].sum(axis=0)
        q = x["q"]
        big = (f"<div class='big'><div><span>held for Energinet</span><b>{held.sum():.0f} MW-hours</b></div>"
               + "".join(f"<div><span>{k}</span><b>{v:.0f}</b></div>" for k, v in zip(PRODUCTS, held))
               + (f"<div><span>buy</span><b>{hours(windows(q < 0))}</b></div>"
                  f"<div><span>sell</span><b>{hours(windows(q > 0))}</b></div>" if q is not None else
                  f"<div><span>day-ahead</span><b style='color:{GREY}'>after 10:30</b></div>")
               + "</div>")
        note = (f"<p class='note'>Energinet published no {x['missing']} prices that morning, so {x['missing']} was "
                f"left out.</p>" if x["missing"] else "")
        parts.append(card(f"Plan for {d:%A %d %b}", big + day_chart(x) + note))
        # the newest day with its trades planned (before 10:30 tomorrow's aren't)
        rd = max([k for k in days if days[k]["q"] is not None], default=None)
        rk = mix_risk(rd, days[rd]) if rd is not None else None
        if rk is not None and not np.any(np.abs(rk["q"]) > 1e-6):
            # nothing traded: no spread to draw
            parts.append(card(f"Risk, {rd:%A %d %b}", "<p class='note'>No day-ahead trades, so no price risk. "
                              + (f"The reserves pay {eur(rk['cap'])}." if rk["known"] else "The reserve prices aren't out yet.")
                              + "</p>"))
        elif rk is not None:
            # the reserve income shifts the profit up; the spread comes from the trades only
            fig, L = trade_chart(rk["f"], rk["q"], rk["S"], rk["cost"] - rk["cap"], "ensemble", windows)
            if rk["actual"] is not None:
                fig.add_trace(go.Scatter(x=np.arange(24) + 0.5, y=rk["actual"], mode="markers", name="Real price",
                                         marker=dict(size=7, color="#ffffff", line=dict(color=INK, width=1.8)),
                                         hovertemplate="Real %{y:.0f} €/MWh<extra></extra>"), row=1, col=1)
            fig.update_layout(legend=dict(y=-0.08))
            ts = tail_stats(L["profit"])
            loss = float((L["profit"] < 0).mean())
            hist = []
            for dd, xx in sorted(days.items()):
                if dd >= rd or xx["backfill"]:
                    continue
                r = mix_risk(dd, xx)
                got = scored.set_index("date")["split day"].get(dd) if scored is not None else None
                if r is None or not r["known"] or got is None or pd.isna(got):
                    continue
                prof = r["f"] @ r["q"] + r["S"] @ r["q"] - r["cost"] + r["cap"]
                hist.append({"date": dd, "expected": prof.mean(), "floor": tail_stats(prof)["floor"], "realized": got})
            recent = pd.DataFrame(hist).tail(30)
            k = int((recent["realized"] < recent["floor"]).sum()) if len(recent) else 0
            strip = (f"<div class='strip'><span>last {len(recent)} days, {k} below the bad day</span>"
                     f"{promise_strip(recent)}</div>" if len(recent) else "")
            kept = "" if rk["known"] else "<p class='note'>Energinet's reserve prices for this day aren't out yet, so the profit shown is the trades only.</p>"
            big = (f"<div class='big'><div><span>expected</span><b>{eur(ts['expected'])}</b></div>"
                   f"<div><span>bad day (1 in 20)</span><b style='color:{RED}'>{eur(ts['floor'])}</b></div>"
                   f"<div><span>chance of a loss</span><b>{'<1%' if loss < 0.005 else f'{loss:.0%}'}</b></div>"
                   f"<div><span>of it, reserves</span><b>{eur(rk['cap'])}</b></div>{strip}</div>")
            parts.append(card(f"Risk, {rd:%A %d %b}", big + style(fig, 440, top=30) + kept
                              + "<p class='note'>The trades are run through past forecast errors, as on the Day-ahead tab. "
                                "The reserve income is known once Energinet's auction is done, so it moves the profit up "
                                "without adding risk. Energy from activations is on the P&L tab, apart.</p>"))
        paid = dict(zip(scored["date"], scored["split day"])) if scored is not None else {}
        cap_paid = dict(zip(scored["date"], scored["capacity part"])) if scored is not None else {}
        parts.append(card("What the battery did, every day", days_strip(days, paid, cap_paid)))

    if len(ho_bf) or len(ho_live):
        allh = pd.concat([ho_bf, ho_live]).sort_values("date")
        fig = go.Figure(go.Scatter(x=[allh["date"].min() - DAY] + list(allh["date"]),
                                   y=[0] + list(allh["split day"].cumsum()), mode="lines+markers",
                                   name="Mix", line=dict(color=COL["hands-off"], width=2.5),
                                   marker=dict(size=5),
                                   hovertemplate="%{y:,.0f} €"))
        fig.add_trace(go.Scatter(x=[allh["date"].min() - DAY] + list(allh["date"]),
                                 y=[0] + list(allh["day-ahead only"].cumsum()), mode="lines",
                                 name="Day-ahead only, same days", line=dict(color=COL["day-ahead only"], width=1.5),
                                 hovertemplate="%{y:,.0f} €"))
        fig.update_yaxes(ticksuffix=" €", tickformat=",.0f", rangemode="tozero")
        fig.update_xaxes(tickformat="%d %b")
        s_ho = stats(ho_live.set_index("date")["split day"]) if len(ho_live) else None
        rows = []
        if s_ho:
            rows.append((f"Live, since {ho_live['date'].min():%d %b}", COL["hands-off"], s_ho, np.nan))
        if len(ho_bf):
            rows.append(("Made afterwards", BEIGE, stats(ho_bf.set_index("date")["split day"]), np.nan))
        if s_ho:
            parts.append(f"""<div class='kpis'>
{kpi(f"Since {ho_live['date'].min():%d %b}", eur(s_ho['total']), f"{eur(s_ho['a day'])} a day, {s_ho['days']} days", COL["hands-off"])}
{kpi("Day-ahead only, same days", eur(ho_live['day-ahead only'].mean()), "a day", COL["day-ahead only"])}
{kpi("Deepest drawdown", eur(s_ho['drawdown']), f"{pct(s_ho['profit days'])} of days with a profit", GREY)}
{act_kpi("mix", allh.set_index("date")["split day"])}
</div>""")
        parts.append(card("Track record, added up after fees and wear", style(fig, 340)))
        parts.append(card("Live and made afterwards", stats_table(rows, share=False)))
    parts.append(NOTE.format(" Capacity is chosen before Energinet's 07:30 auctions on what is known then; day-ahead "
                             "is planned on the price forecast in what is left. Days made afterwards use only what "
                             "was known each morning and are kept in their own file."))
    return "".join(parts)


# ---------------------------------------------------------------- tab 4: p&l

def activations(strategy):
    """daily € from activations for a strategy (activation.py), empty if not made yet"""
    f = Path("results/activations_live.csv")
    if not f.exists():
        return pd.Series(dtype=float)
    a = pd.read_csv(f, parse_dates=["date"])
    return a[a["strategy"] == strategy].set_index("date")["activations"]


ACT = {"energinet only": "reserves only", "hands-off": "mix"}


def act_kpi(strategy, paid):
    """€ a day with the energy from activations added, over the days both have"""
    a = activations(strategy)
    both = paid.index.intersection(a.index)
    if not len(both):
        return ""
    return kpi("With activations", eur((paid[both] + a[both]).mean()),
               f"a day, {eur(a[both].mean())} of it from activations ({len(both)} days, see P&L)", GREY)


def live_series():
    """the three strategies' daily p&l over the same days from 13 oct, and each one's perfect foresight"""
    sc = read_pair("reserves_only", "live_scored")
    series = {"day-ahead only": tr_live.set_index("date")["earned"],
              "energinet only": sc.set_index("date")["paid"] if len(sc) else pd.Series(dtype=float),
              "hands-off": scored.set_index("date")["split day"] if scored is not None else pd.Series(dtype=float)}
    end = min(x.index.max() for x in series.values() if len(x))
    idx = pd.date_range(LAUNCH, end)
    series = {k: x.reindex(idx) for k, x in series.items()}
    pf = pd.DataFrame(index=idx)
    if Path("results/perfect_live.csv").exists():
        pf = pd.read_csv("results/perfect_live.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    pf = pf.rename(columns={"reserves only": "energinet only", "mix": "hands-off",
                            "reserves only, with activations": "energinet only+act", "mix, with activations": "hands-off+act"})
    return series, idx, pf


def pnl_tab():
    """the three strategies' p&l over the same days, one at a time"""
    series, idx, pf = live_series()
    picker = "".join(f"<button data-pnl='{i}'{' class=active' if i == 0 else ''}>{NAME[k]}</button>"
                     for i, k in enumerate(series))
    views = ""
    for i, (k, v) in enumerate(series.items()):
        st = stats(v)
        best = pf[k] if k in pf else pd.Series(np.nan, index=idx)
        both = v.notna() & best.notna()
        share = v[both].sum() / best[both].sum() if both.any() else np.nan
        fig = go.Figure()
        if best.notna().any():
            fig.add_trace(go.Scatter(x=[idx[0] - DAY] + list(idx), y=[0] + list(best.fillna(0).cumsum()), mode="lines",
                                     name="Perfect foresight", line=dict(color=BEIGE, width=2, dash="dot"),
                                     hovertemplate="perfect foresight %{y:,.0f} €<extra></extra>"))
        fig.add_trace(go.Scatter(x=[idx[0] - DAY] + list(idx), y=[0] + list(v.fillna(0).cumsum()), mode="lines+markers",
                                 name=NAME[k], line=dict(color=COL[k], width=2.5), marker=dict(size=5),
                                 hovertemplate="%{y:,.0f} €<extra></extra>"))
        act = activations(ACT[k]).reindex(idx) if k in ACT else pd.Series(dtype=float)
        with_act = v + act.fillna(0) if act.notna().any() else None
        if with_act is not None:
            fig.add_trace(go.Scatter(x=[idx[0] - DAY] + list(idx), y=[0] + list(with_act.fillna(0).cumsum()), mode="lines",
                                     name="With activations", line=dict(color=COL[k], width=1.5, dash="dash"),
                                     hovertemplate="with activations %{y:,.0f} €<extra></extra>"))
        fig.update_yaxes(ticksuffix=" €", tickformat=",.0f", rangemode="tozero")
        fig.update_xaxes(tickformat="%d %b")
        best_act = pf[k + "+act"] if k + "+act" in pf else pd.Series(np.nan, index=idx)
        ba = with_act.notna() & best_act.notna() if with_act is not None else None
        share_act = with_act[ba].sum() / best_act[ba].sum() if ba is not None and ba.any() else np.nan
        act_kpi = (kpi("With activations", eur(with_act.mean()),
                       f"a day, {eur(act.mean())} of it from activations, worst {eur(act.min())}; "
                       f"{pct(share_act)} of perfect foresight with activations", GREY)
                   if with_act is not None else "")
        bars = go.Figure(go.Bar(x=idx, y=v, marker_color=np.where(v.fillna(0) < 0, RED, COL[k]), width=0.7 * 864e5,
                                hovertemplate="%{x|%a %d %b}: %{y:,.0f} €<extra></extra>"))
        bars.update_yaxes(ticksuffix=" €")
        bars.update_xaxes(tickformat="%d %b")
        m = v.groupby(v.index.to_period("M"))
        months = "".join(f"<tr><td>{p.strftime('%b %Y')}</td><td class='n'>{int(g.notna().sum())}</td><td class='n'>{eur(g.sum())}</td>"
                         f"<td class='n'>{eur(g.mean())}</td><td class='n'>{eur(g.max())}</td><td class='n'>{eur(g.min())}</td></tr>"
                         for p, g in m)
        views += f"""<div class='pv'{'' if i == 0 else ' hidden'} data-pnl='{i}'>
<div class='kpis'>
{kpi("In total", eur(st['total']), f"{st['days']} days, {idx[0]:%d %b} to {idx[-1]:%d %b}", COL[k])}
{kpi("A day", eur(st['a day']), f"best {eur(v.max())}, worst {eur(v.min())}", GREY)}
{kpi("Of perfect foresight", pct(share), f"{eur(best[both].mean())} a day knowing the prices", GREY)}
{kpi("Days with a profit", pct(st['profit days']), f"deepest drawdown {eur(st['drawdown'])}", GREY)}
{act_kpi}
</div>
{card("Added up", style(fig, 320))}
{card("Each day", style(bars, 240))}
{card("By month", "<table><tr><th>Month</th><th class='n'>Days</th><th class='n'>In total</th><th class='n'>A day</th>"
      f"<th class='n'>Best day</th><th class='n'>Worst day</th></tr>{months}</table>")}
</div>"""
    return f"""<div class='picker'>{picker}</div>{views}
{NOTE.format(" After fees and wear. Every strategy on the same days; days made afterwards use only what was known "
             "each morning and are kept in their own files. Perfect foresight: the same strategy planned on the real "
             "prices of the day. With activations: the energy Energinet called from the capacity held, the battery's "
             "share pro rata, paid the activation price and bought back at the day-ahead price with the loss and wear; "
             "perfect foresight's activations are counted the same way on the capacity it held.")}"""


# ---------------------------------------------------------------- tab 3: backtest

def backtest_tab():
    d = pd.read_csv("results/backtest_daily.csv", parse_dates=["date"], dtype={"cycles": str})
    pick = {"day-ahead only": ("trader", "-", "1"), "energinet only": ("energinet, yesterday's best", "none", "free"),
            "hands-off": ("hands-off", "none", "1"), "perfect foresight": ("perfect foresight", "none", "1")}
    v = {k: d[(d.strategy == s) & (d.end == "start") & (d.activations == a) & (d.cycles == c)].set_index("date")["total"]
         for k, (s, a, c) in pick.items()}
    common = v["energinet only"].index
    v = {k: x.reindex(common) for k, x in v.items()}
    st = {k: stats(x) for k, x in v.items()}
    pf = st["perfect foresight"]["total"]
    # each strategy's own perfect foresight: the same method on the real prices
    sel = lambda s_, a, c: d[(d.strategy == s_) & (d.end == "start") & (d.activations == a) & (d.cycles == c)]
    own = {"day-ahead only": sel("trader, hindsight", "-", "1").set_index("date")["total"],
           "energinet only": sel("energinet FCR", "none", "free").set_index("date")["total"].to_frame("FCR").join(
               [sel(f"energinet {k}", "none", "free").set_index("date")["total"].rename(k) for k in ["aFRR up", "mFRR up"]]
           ).max(axis=1),
           "hands-off": v["perfect foresight"]}
    own = {k: x.reindex(common) for k, x in own.items()}
    # with activations (pro rata to energinet's activated volumes), each against its own perfect foresight with them
    wa = {"energinet only": sel("energinet, yesterday's best", "pro rata", "free").set_index("date")["total"],
          "hands-off": sel("hands-off", "pro rata", "1").set_index("date")["total"]}
    wa = {k: x.reindex(common) for k, x in wa.items()}
    own_wa = {"energinet only": sel("energinet FCR", "pro rata", "free").set_index("date")["total"].to_frame("FCR").join(
                  [sel(f"energinet {k}", "pro rata", "free").set_index("date")["total"].rename(k) for k in ["aFRR up", "mFRR up"]]
              ).max(axis=1).reindex(common),
              "hands-off": sel("perfect foresight", "pro rata", "1").set_index("date")["total"].reindex(common)}

    fig = go.Figure()
    for k in ["perfect foresight", "hands-off", "energinet only", "day-ahead only"]:
        fig.add_trace(go.Scatter(x=common, y=v[k].cumsum(), mode="lines", name=NAME[k],
                                 line=dict(color=COL[k], width=1.5 if k == "perfect foresight" else 2.5,
                                           dash="dot" if k == "perfect foresight" else "solid"),
                                 hovertemplate="%{y:,.0f} €"))
    for k in ["hands-off", "energinet only"]:
        fig.add_trace(go.Scatter(x=common, y=wa[k].fillna(0).cumsum(), mode="lines", name=f"{NAME[k]}, with activations",
                                 line=dict(color=COL[k], width=1.5, dash="dash"), hovertemplate="%{y:,.0f} €"))
    fig.update_yaxes(ticksuffix=" €", tickformat=",.0f")
    cum_chart = style(fig, 380)

    month = pd.DataFrame(v).groupby(common.to_period("M")).mean()
    fig = go.Figure()
    for k in ["day-ahead only", "energinet only", "hands-off"]:
        fig.add_trace(go.Bar(x=month.index.strftime("%b %y"), y=month[k], name=NAME[k], marker_color=COL[k],
                             hovertemplate="%{y:,.0f} € a day"))
    fig.add_trace(go.Scatter(x=month.index.strftime("%b %y"), y=month["perfect foresight"], mode="markers",
                             name="Perfect foresight", marker=dict(color=GREY, size=10, symbol="line-ew-open", line=dict(width=2)),
                             hovertemplate="%{y:,.0f} € a day"))
    fig.update_layout(bargap=0.25)
    fig.update_yaxes(ticksuffix=" €")
    month_chart = style(fig, 320)

    # what holding 1 MW of afrr up costs in lost day-ahead profit, by hour of day (opportunity/opportunity.py)
    hr = pd.read_csv("opportunity/results/hourly.csv", parse_dates=["date"])
    span = f"{hr['date'].min():%b %Y} to {hr['date'].max():%b %Y}"
    hr = hr.groupby("hour")[["lost", "aFRR up"]].mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=hr.index, y=hr["lost"], name="Day-ahead profit given up", marker_color=BEIGE,
                         hovertemplate="%{x}:00 given up %{y:.0f} €<extra></extra>"))
    fig.add_trace(go.Scatter(x=hr.index, y=hr["aFRR up"], name="aFRR up pays", mode="lines+markers",
                             line=dict(color=COL["energinet only"], width=2.5), marker=dict(size=6),
                             hovertemplate="%{x}:00 aFRR up pays %{y:.0f} €<extra></extra>"))
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)])
    fig.update_yaxes(ticksuffix=" €")
    cost_chart = style(fig, 300)

    rows = [(NAME[k], COL[k], st[k], st[k]["total"] / own[k].sum()) for k in ["day-ahead only", "energinet only", "hands-off"]]
    rows += [(f"{NAME[k]}, with activations", COL[k], stats(wa[k]), wa[k].sum() / own_wa[k].sum()) for k in ["energinet only", "hands-off"]]
    return f"""
<div class='kpis'>
{kpi("Day-ahead only", eur(st['day-ahead only']['a day']), f"a day, {st['day-ahead only']['total'] / own['day-ahead only'].sum():.0%} of its perfect foresight", COL["day-ahead only"])}
{kpi("Reserves only", eur(st['energinet only']['a day']), f"a day, {st['energinet only']['total'] / own['energinet only'].sum():.0%} of its perfect foresight; {eur(wa['energinet only'].mean())} with activations", COL["energinet only"])}
{kpi("Mix", eur(st['hands-off']['a day']), f"a day, {st['hands-off']['total'] / pf:.0%} of its perfect foresight; {eur(wa['hands-off'].mean())} with activations", COL["hands-off"])}
</div>
{card(f"Added up, {common.min():%d %b %Y} to {common.max():%d %b %Y}", cum_chart)}
{card("Each strategy", stats_table(rows) + "<p class='note'>Of perfect foresight: against the same strategy "
      "planned on the real prices of the day, with activations against its perfect foresight with them. The dotted "
      "line is the mix's perfect foresight; dashed: with activations.</p>")}
{card("€ a day, by month", month_chart)}
{card(f"Holding 1 MW of aFRR up for an hour: what it costs and what it pays, {span}", cost_chart)}
<p class='note'>Day-ahead only: buys and sells on the price forecast. Reserves only: each day the reserve that paid most
the day before, all day. Mix: at 07:30 the day before, capacity on that day's prices, then day-ahead on the forecast in
what is left. Every plan uses only what was known when it was made. Quarter-hours; the days the clocks change are left
out.</p>"""


# ---------------------------------------------------------------- tab 4: method

def method_tab():
    return card("How it works", f"""
<p>A simulated 1 MW / 2 MWh battery in DK1, 90% round trip, at most one full cycle a day, back at the charge it
started with by midnight. Three ways to use it:</p>
<table>
<tr><td>Day-ahead only</td><td>Buys and sells on the price forecast, before the 12:00 auction.</td></tr>
<tr><td>Reserves only</td><td>Before 07:30 the day before: the one reserve that paid most that day, all day.</td></tr>
<tr><td>Mix</td><td>Reserves hour by hour, then day-ahead in what is left.</td></tr>
</table>
<p>The mix's day:</p>
<table>
<tr><td>07:30 the day before</td><td>Capacity for Energinet's FCR, aFRR up and mFRR up, hour by hour, on that day's
day-ahead and reserve prices.</td></tr>
<tr><td>10:30</td><td>The <a href="https://github.com/jacobazu/dk1-price-forecasting">DK1 price forecast</a> plans
day-ahead buying and selling in the power and charge left.</td></tr>
<tr><td>12:00</td><td>Day-ahead auction.</td></tr>
<tr><td>The day</td><td>Paid the real day-ahead and reserve prices.</td></tr>
</table>
<p>Risk of the day-ahead plan: past days' forecast errors, scaled by how large they have been lately, run
through the plan. The bad day is the worst 1 in 20 of those.</p>
<p>Costs: Nord Pool's fee, {FEE} €/MWh bought or sold, and wear, {WEAR:.0f} €/MWh sold (an assumption). No grid
tariffs or taxes.</p>
<p>Assumptions: the battery takes the market price and doesn't move it. Reserves pay the clearing price for capacity;
energy from activations is counted apart, as "with activations": the battery's share of each call pro rata,
paid the activation price, bought back at the same quarter-hour's day-ahead price with the loss and wear. A battery this small may sell {MOST["FCR"]:g} MW of FCR; a full MW of aFRR or mFRR takes a
recharging plan Energinet has approved, with the same power kept free to buy the energy back
(<a href="{LIMITS}">Energinet, section 10.1</a>). Left out: an aggregator's fee, getting those approvals and the grid
company's, bids that don't clear.</p>
<p>Data: <a href="https://www.energidataservice.dk">Energi Data Service</a> (Energinet).
Code: <a href="{REPO}">GitHub</a>.</p>""")


RIGHT = ("Backtest", "Method")


def render(tabs):
    # the strategies on the left, backtest and method far right
    btn = lambda i, k: f"<button data-tab='t{i}'{' class=active' if i == 0 else ''}>{k}</button>"
    nav = "".join(btn(i, k) for i, k in enumerate(tabs) if k not in RIGHT)
    nav_right = "".join(btn(i, k) for i, k in enumerate(tabs) if k in RIGHT)
    panes = "".join(f"<section id='t{i}'{' class=active' if i == 0 else ''}>{v}</section>" for i, v in enumerate(tabs.values()))
    now = datetime.now(timezone.utc)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DK1 battery</title>
<script src="{PLOTLY_JS}"></script>
<style>
  html {{ background: #ffffff; }}
  body {{ margin: 0; min-height: 100vh; color: {INK}; font: 15px/1.55 {FONT}; background: #ffffff; }}
  header {{ padding: 16px 24px 0; border-bottom: 1px solid {LINE}; display: flex; flex-wrap: wrap; align-items: flex-end;
           gap: 6px 32px; }}
  header h1 {{ font-size: 18px; font-weight: 600; margin: 0 0 11px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 0 22px; }}
  nav button {{ font: 15px {FONT}; color: {GREY}; background: none; border: 0; border-bottom: 2px solid transparent;
               padding: 0 0 10px; margin-bottom: -1px; cursor: pointer; }}
  nav button:hover {{ color: {INK}; }}
  nav button.active {{ color: {INK}; border-bottom-color: {INK}; }}
  nav.right {{ margin-left: auto; }}
  header .links {{ font-size: 14px; display: flex; align-items: center; gap: 18px; padding-bottom: 11px; }}
  header .links a {{ color: {GREY}; text-decoration: none; }}
  header .links a:hover {{ color: {INK}; }}
  header .links svg {{ display: block; fill: {GREY}; }}
  main {{ max-width: 1240px; margin: 0 auto; padding: 22px 24px 32px; }}
  section {{ display: none; }}
  section.active {{ display: block; }}
  .card {{ margin: 0 0 36px; min-width: 0; }}
  .card-title {{ font-size: 16px; font-weight: 600; margin: 0 0 8px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px 36px; margin: 0 0 36px; }}
  .kpis .card {{ margin: 0; }}
  .kpi-label {{ color: {GREY}; font-size: 14px; }}
  .kpi-value {{ font-size: 28px; line-height: 1.25; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ color: {GREY}; font-size: 13.5px; }}
  .grid2 {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0 44px; }}
  .grid2 > * {{ min-width: 0; }}
  .big {{ display: flex; gap: 12px 40px; align-items: flex-end; flex-wrap: wrap; margin: 4px 0 10px; }}
  .big span {{ display: block; color: {GREY}; font-size: 14px; }}
  .big b {{ font-size: 26px; font-weight: 400; font-variant-numeric: tabular-nums; line-height: 1.15; }}
  .pill {{ font-size: 14px; margin: 0 0 16px; }}
  .pill.red {{ color: #991b1b; }}
  .picker {{ display: flex; gap: 0 22px; margin: 0 0 26px; font-size: 15px; }}
  .picker button {{ font: 15px {FONT}; color: {GREY}; background: none; border: 0; padding: 0; cursor: pointer; }}
  .picker button:hover {{ color: {INK}; }}
  .picker button.active {{ color: {INK}; text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 5px; }}
  .intro p {{ font-size: 17px; color: {INK}; max-width: 70ch; margin: 4px 0 28px; }}
  .log {{ max-width: 70ch; margin: 28px 0 10px; font-size: 12px; color: {GREY}; }}
  .log h3 {{ font-size: 12px; font-weight: 600; margin: 0 0 4px; }}
  .log div {{ display: grid; grid-template-columns: 80px 1fr; padding: 1px 0; }}
  .log a {{ display: inline-block; margin-top: 4px; color: {GREY}; }}
  .rows {{ border-top: 1px solid {LINE}; margin: 0 0 20px; }}
  .row {{ display: grid; grid-template-columns: minmax(0, 3fr) 190px 150px minmax(0, 2fr); gap: 0 28px; align-items: center;
         padding: 14px 0; border-bottom: 1px solid {LINE}; color: {INK}; text-decoration: none; }}
  .row:hover {{ background: #fafaf9; }}
  .row b {{ font-size: 17px; font-weight: 600; }}
  .row p {{ margin: 2px 0 0; font-size: 14px; color: {GREY}; }}
  .row .n b {{ display: block; font-size: 22px; font-weight: 400; }}
  .row .n span {{ font-size: 13px; color: {GREY}; }}
  @media (max-width: 700px) {{ .row {{ grid-template-columns: 1fr 1fr; }} .row > div:first-child {{ grid-column: 1 / -1; }} }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 8px; }}
  .big .strip {{ margin-left: auto; }}
  .big .strip span {{ font-size: 13px; }}
  @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} nav.right {{ margin-left: 0; }} }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 7px 8px 7px 0; border-bottom: 1px solid {LINE}; vertical-align: top; }}
  th {{ color: {GREY}; font-weight: 500; font-size: 13px; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  p {{ color: #44403c; max-width: 80ch; }}
  .note {{ color: {GREY}; font-size: 13.5px; }}
  a {{ color: {AQUA}; text-underline-offset: 2px; }}
  footer {{ max-width: 1240px; margin: 0 auto; padding: 0 24px 28px; color: {GREY}; font-size: 13px; }}
  .stale {{ position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; background: #fef2f2; color: #991b1b;
           border-top: 1px solid #fecaca; font-size: 14px; padding: 10px 20px; text-align: center; }}
</style>
</head>
<body>
<header><h1>DK1 battery</h1><nav>{nav}</nav><nav class="right">{nav_right}</nav>
<span class="links"><a href="https://jacobq.dk/">jacobq.dk</a><a href="{REPO}" aria-label="GitHub">{CODE_ICON}</a></span></header>
<main>{panes}</main>
<footer>Updated {now:%d %b %Y %H:%M} UTC</footer>
<div id="stale" class="stale" data-built="{now:%Y-%m-%dT%H:%M:%SZ}" hidden></div>
<script>
// banner when the page is more than 30 hours old
(() => {{
  const el = document.getElementById("stale"), built = new Date(el.dataset.built);
  if (Date.now() - built > 30 * 3600 * 1000) {{
    el.textContent = "Not updated since " + built.toLocaleString("en-GB", {{ timeZone: "Europe/Copenhagen",
      day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }}) + " (Danish time). The daily update has not run.";
    el.hidden = false;
  }}
}})();
const resize = () => document.querySelectorAll("section.active .plotly-graph-div").forEach(g => {{ if (g.offsetParent) Plotly.Plots.resize(g); }});
// a link can open one tab: #tab-t2
const hashTab = () => {{
  const b = document.querySelector(`nav button[data-tab="${{location.hash.replace("#tab-", "")}}"]`);
  if (b && location.hash.startsWith("#tab-")) b.click();
}};
window.addEventListener("hashchange", hashTab);
document.querySelectorAll("a[href^='#tab-']").forEach(a => a.addEventListener("click", () => setTimeout(hashTab, 0)));
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {{
  document.querySelectorAll("nav button, section").forEach(e => e.classList.remove("active"));
  b.classList.add("active");
  document.getElementById(b.dataset.tab).classList.add("active");
  resize();
}});
// p&l: one strategy at a time
document.querySelectorAll(".picker button").forEach(b => b.onclick = () => {{
  document.querySelectorAll(".picker button").forEach(e => e.classList.toggle("active", e === b));
  document.querySelectorAll(".pv").forEach(v => v.hidden = v.dataset.pnl !== b.dataset.pnl);
  document.querySelectorAll(".pv:not([hidden]) .plotly-graph-div").forEach(g => Plotly.Plots.resize(g));
}});
hashTab();
resize();
</script>
</body>
</html>
"""


Path("docs").mkdir(exist_ok=True)
NAMES = ["Overview", "Day-ahead", "Reserves", "Mix", "P&L", "Backtest", "Method"]
Path("docs/index.html").write_text(render({"Overview": overview_tab(NAMES), "Day-ahead": dayahead_tab(), "Reserves": reserves_tab(),
                                           "Mix": mix_tab(), "P&L": pnl_tab(),
                                           "Backtest": backtest_tab(), "Method": method_tab()}), encoding="utf-8")
Path("docs/backtest.html").unlink(missing_ok=True)
print(f"docs/index.html: day-ahead {len(tr_live)} live days, hands-off {len(ho_live)} live days, next plan {latest:%d %b %Y}")

# summary for the desk page (jacobq.dk/desk), which pulls every project into one book
nxt = tr.iloc[-1]
planned = nxt["date"] == latest and pd.isna(nxt["earned"])
qn = np.where(np.abs(nxt["q"]) < 1e-6, 0, nxt["q"])
position = f"Buy {hours(windows(qn < 0))}, sell {hours(windows(qn > 0))}" if (qn != 0).any() else "No trade"
share_live = tr_live["earned"].sum() / tr_live["perfect"].sum()
share_bt = tr_bt["earned"].sum() / tr_bt["perfect"].sum()
desk = {
    "name": "Battery, day-ahead", "url": "https://jacobq.dk/dk1-battery-trade/",
    "updated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
    "status": {"ok": bool(planned), "text": f"Plan for {latest:%a %d %b} saved" if planned else f"No plan for {latest:%a %d %b}"},
    "tomorrow": {"date": f"{latest:%Y-%m-%d}", "position": position, "expected": round(float(nxt["planned"]))}
    if planned else None,
    "pnl": {"dates": tr_live["date"].dt.strftime("%Y-%m-%d").tolist(), "daily": tr_live["earned"].round(2).tolist(),
            "expected": tr_live["planned"].round(2).tolist()},
    # tomorrow hour by hour: MWh (+ sell, - buy) and the forecast price
    "plan": {"q": np.round(qn, 2).tolist(), "price": np.round(nxt["f"], 1).tolist()} if planned else None,
    # the aim is the backtest's share
    "checks": [{"name": "Of perfect foresight", "value": f"{share_live:.0%}", "x": round(100 * share_live, 1),
                "aim": round(100 * share_bt), "lo": 50, "hi": 100,
                "light": "green" if share_live >= share_bt - 0.05 else "amber"}],
}
Path("docs/desk.json").write_text(json.dumps(desk, ensure_ascii=False), encoding="utf-8")
