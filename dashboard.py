"""Battery dashboard: docs/index.html (live) and docs/backtest.html. Runs daily."""
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from battery import SETUP, battery_schedule
from costs import WEAR, cost_of, costs
from data import MODELS, load_all, wide
from opportunity.opportunity import nw_t

ACCENT, GREEN, RED, TEAL = "#c0800c", "#15803d", "#b91c1c", "#1c7fb0"
INK, GREY, LINE, GRID, BEIGE = "#1c1917", "#78716c", "#e7e5e4", "#f0ece8", "#d6d3d1"
AQUA, AMBER = "#9a5b06", "#b32640"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
# codeberg icon
CODE_ICON = ('<svg width="18" height="18" viewBox="0 0 4.2333 4.2333" fill="currentColor" aria-hidden="true">'
             '<g transform="matrix(0.06551432,0,0,0.06551432,-2.232417,-1.431776)">'
             '<path opacity=".5" transform="matrix(0.37058478,0,0,0.37058478,-15690.065,2662.0533)" d="m '
             '42519.285,-7078.7891 a 0.76086879,0.56791688 0 0 0 -0.738,0.6739 l 33.586,125.8886 a '
             '87.182358,87.182358 0 0 0 39.381,-33.7636 l -71.565,-92.5196 a 0.76086879,0.56791688 0 0 0 '
             '-0.664,-0.2793 z"/><path transform="matrix(1.4006354,0,0,1.4006354,-15690.065,2662.0533)" d="m '
             '11249.461,-1883.6961 c -12.74,0 -23.067,10.3275 -23.067,23.0671 0,4.3335 1.22,8.5795 3.522,12.2514 '
             'l 19.232,-24.8636 c 0.138,-0.1796 0.486,-0.1796 0.624,0 l 19.233,24.8646 c 2.302,-3.6721 '
             '3.523,-7.9185 3.523,-12.2524 0,-12.7396 -10.327,-23.0671 -23.067,-23.0671 z"/>'
             '</g></svg>')
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"
LAUNCH = pd.Timestamp("2026-10-13")  # first day traded on a live forecast
LABELS = {"ensemble": "Ensemble", "bmtx": "BMT-X", "learx": "LEAR-X", "xgbx": "XGBoost-X"}
COLORS = {"ensemble": ACCENT, "bmtx": "#b32640", "learx": TEAL, "xgbx": "#5b8a1a"}  # as on the price dashboard
COSTS = costs()  # nord pool fee + wear


def eur(x):
    return f"{'-' if x < -0.5 else ''}{abs(x):,.0f} €"


def windows(mask):
    """Runs of hours where mask is true, as (first hour, end hour)."""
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


def battery_fill(q, setup=SETUP):
    eff = np.sqrt(setup["eff_rt"])
    return np.concatenate([[0], np.cumsum(np.where(q < 0, -q * eff, -q / eff))])


def nw_test(x):
    """mean of a daily series and its newey-west p"""
    m, t = nw_t(x)
    return m, 2 * norm.sf(abs(t))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    out = np.empty(len(p))
    out[o] = adj
    return out


def style(fig, height, top=10, hover="x unified"):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=top, b=10), font=dict(family=FONT, color=GREY, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode=hover,
        legend=dict(orientation="h", x=0, y=-0.15, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e7e5e4", font=dict(color=INK, family=FONT)))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, color=GREY)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BEIGE, color=GREY)
    return fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displayModeBar=False, responsive=True))


def run(m):
    """Every day with a forecast: the plan on forecast m and what it earned."""
    dates = np.sort(fc["date"].unique())
    F, A = wide(fc, m), wide(fc, "actual")
    rows = []
    for i in range(len(dates)):
        if np.isnan(F[i]).any():
            continue
        f, a = F[i], A[i]
        q = battery_schedule(f, costs=COSTS)
        cost = cost_of(q, COSTS)
        known = not np.isnan(a).any()
        qp = battery_schedule(a, costs=COSTS) if known else None
        rows.append({"date": pd.Timestamp(dates[i]), "live": pd.Timestamp(dates[i]) >= LAUNCH,
                     "expected": f @ q - cost, "cost": cost,
                     "gross": a @ q if known else np.nan,
                     "realized": a @ q - cost if known else np.nan,
                     "perfect": a @ qp - cost_of(qp, COSTS) if known else np.nan,
                     "q": q, "f": f})
    return pd.DataFrame(rows)


# the same battery planned on each of the four forecasts
fc = load_all()
latest = fc["date"].max()
day = latest.strftime("%a %d %b")
runs = {m: run(m) for m in MODELS}

# no plan until the price forecast is saved
now_dk = pd.Timestamp.now(tz="Europe/Copenhagen")
tomorrow = now_dk.normalize().tz_localize(None) + pd.Timedelta(days=1)
missing = ""
if latest < tomorrow:
    late = now_dk.hour >= 12
    missing = (f"<div class='pill red'>No plan for {tomorrow:%a %d %b}{'' if late else ' yet, it comes about 10:30'}."
               f" Showing {day}.</div>")

# what each plan earned, side by side
cmp_days = runs["ensemble"].dropna(subset=["realized"])[["date", "live", "perfect"]]
for m in MODELS:
    done_m = runs[m].dropna(subset=["realized"])[["date", "realized"]].rename(columns={"realized": m})
    cmp_days = cmp_days.merge(done_m, on="date", how="left")
lc, bc = cmp_days[cmp_days["live"]], cmp_days[~cmp_days["live"]]


def compare(d, tests):
    """One row per forecast: P&L after costs, share of perfect, and the daily difference to the ensemble."""
    rows, ps = [], []
    for m in MODELS:
        x = d.dropna(subset=[m])
        r = {"model": m, "days": len(x), "total": x[m].sum(), "share": x[m].sum() / x["perfect"].sum(),
             "loss_days": int((x[m] < 0).sum()), "diff": np.nan, "p": np.nan}
        if tests and m != "ensemble":
            r["diff"], r["p"] = nw_test((x[m] - x["ensemble"]).to_numpy())
            ps.append(r["p"])
        rows.append(r)
    out = pd.DataFrame(rows)
    if tests:
        out.loc[out["model"] != "ensemble", "p"] = holm(ps)
    return out


def pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def compare_table(c, tests, sel):
    head = ("<tr><th>Forecast</th><th class='n'>Days</th><th class='n'>After costs</th><th class='n'>Share of perfect</th>"
            + ("<th class='n'>Loss days</th><th class='n'>vs ensemble, a day</th>" if tests else "") + "</tr>")
    body = "".join(
        f"<tr{' class=sel' if r.model == sel else ''}><td>{LABELS[r.model]}</td>"
        f"<td class='n'>{r.days}</td><td class='n'>{eur(r.total)}</td><td class='n'>{r.share:.0%}</td>"
        + (f"<td class='n'>{r.loss_days}</td><td class='n'>"
           f"{'' if np.isnan(r.p) else f'{r.diff:+.1f} € (p {pval(r.p)})'}</td>" if tests else "") + "</tr>"
        for r in c.itertuples())
    return f"<table>{head}{body}</table>"


live_cmp = compare(lc, tests=False) if len(lc) else None
bt_cmp = compare(bc, tests=True)


def cum_lines(fig, d, x, sel, markers):
    """Added-up P&L of every forecast, the chosen one on top and thicker."""
    mode = "lines+markers" if markers else "lines"
    first = [0] if markers else []
    for m in [k for k in MODELS if k != sel] + [sel]:
        fig.add_trace(go.Scatter(x=x, y=first + list(d[m].fillna(0).cumsum()), mode=mode, name=LABELS[m],
                                 line=dict(color=COLORS[m], width=3 if m == sel else 1.5),
                                 marker=dict(size=7 if m == sel else 5), opacity=1 if m == sel else 0.75,
                                 hovertemplate="%{y:,.0f} €"))


def kpi(label, value, sub, accent):
    return (f"<div class='card kpi' style='--accent:{accent}'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div><div class='kpi-sub'>{sub}</div></div>")


def card(title, body, extra=""):
    return f"<div class='card {extra}'><div class='card-title'>{title}</div>{body}</div>"


def model_pages(m):
    """Plan and P&L (live page), track record (backtest page) for forecast m."""
    days, label = runs[m], LABELS[m]
    done = days.dropna(subset=["realized"])
    nxt = days.iloc[-1]
    live = {}

    # tomorrow
    if nxt["date"] == latest:
        f, q = nxt["f"], np.where(np.abs(nxt["q"]) < 1e-6, 0, nxt["q"])
        x, step = np.arange(24) + 0.5, np.arange(25)
        ticks = dict(range=[0, 24], tickvals=list(range(0, 25, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 25, 3)])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
        for mask, colour in [(q < 0, TEAL), (q > 0, ACCENT)]:
            for a, b in windows(mask):
                fig.add_vrect(x0=a, x1=b, fillcolor=colour, opacity=0.10, line_width=0, layer="below", row=1, col=1)
        fig.add_trace(go.Scatter(x=step, y=np.append(f, f[-1]), mode="lines", line=dict(color=INK, width=2, shape="hv"),
                                 name=f"Forecast ({label})", hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=f, mode="markers", marker=dict(size=14, color="rgba(0,0,0,0)"), showlegend=False,
                                 hovertemplate="%{y:.0f} €/MWh<extra></extra>"), row=1, col=1)
        # once nord pool has published the day's prices (about 13:00 the day before), they go on top of the forecast
        a_next = fc[fc["date"] == latest].sort_values("hour")["actual"].to_numpy()
        if len(a_next) == 24 and not np.isnan(a_next).any():
            fig.add_trace(go.Scatter(x=x, y=a_next, mode="markers", name="Actual price",
                                     marker=dict(size=7, color="#ffffff", line=dict(color=INK, width=1.8)),
                                     hovertemplate="Actual %{y:.0f} €/MWh<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Bar(x=x[q < 0], y=q[q < 0], marker=dict(color=TEAL, cornerradius=4), width=0.6, name="Buy",
                             hovertemplate="Buy %{y:.2f} MWh<extra></extra>"), row=2, col=1)
        fig.add_trace(go.Bar(x=x[q > 0], y=q[q > 0], marker=dict(color=ACCENT, cornerradius=4), width=0.6, name="Sell",
                             hovertemplate="Sell %{y:.2f} MWh<extra></extra>"), row=2, col=1)
        fig.add_trace(go.Scatter(x=step, y=battery_fill(q), mode="lines", line=dict(color=GREY, width=2), name="Stored",
                                 hovertemplate="Stored %{y:.2f} MWh<extra></extra>"), row=2, col=1)
        fig.update_xaxes(**ticks)
        fig.update_yaxes(title_text="€/MWh", row=1, col=1)
        fig.update_yaxes(title_text="MWh", range=[-1.2, 2.2], row=2, col=1)
        fig.update_layout(legend=dict(y=-0.08))
        plan_chart = style(fig, 520)

        last = done.iloc[-1] if len(done) else None
        check = ("" if last is None else
                 f"<p class='check'>Last settled day, {last['date']:%a %d %b}: planned {eur(last['expected'])}, "
                 f"earned <b>{eur(last['realized'])}</b>.</p>")
        actual_piece = (f"<div><span>at the actual prices</span><b style='color:{GREEN if nxt['realized'] >= 0 else RED}'>"
                        f"{eur(nxt['realized'])}</b></div>" if not np.isnan(nxt["realized"]) else
                        f"<div><span>actual prices</span><b style='color:{GREY}'>at 13:00</b></div>")
        live["Plan"] = f"""
<div class='card plain'>
<div class='big'><div><span>{day}, planned</span><b>{eur(nxt['expected'])}</b></div>
<div><span>buy</span><b>{hours(windows(q < 0))}</b></div><div><span>sell</span><b>{hours(windows(q > 0))}</b></div>
{actual_piece}</div>{check}
</div>
{card(f"The trade ({label})", plan_chart)}"""
    else:
        live["Plan"] = card(f"No {label} forecast for {day}", "<p class='note'>The model didn't run for this day. Pick "
                                                              "another forecast at the top.</p>")
    live["Plan"] = missing + live["Plan"]

    # live: every day traded on a live forecast since launch
    lv = done[done["live"]]
    bt_all = done[~done["live"]]
    bt_share, bt_n = bt_all["realized"].sum() / bt_all["perfect"].sum(), len(bt_all)
    pnl = lv["realized"].cumsum()
    drawdown = (pnl - np.maximum.accumulate(np.r_[0, pnl.to_numpy()])[1:]).min() if len(lv) else 0.0

    DAY = pd.Timedelta(days=1)
    start = LAUNCH - DAY
    x_range = [start - DAY / 2, max(lc["date"].max() if len(lc) else LAUNCH, LAUNCH + 6 * DAY) + DAY / 2]
    x_axis = dict(tickformat="%d %b", range=x_range, dtick=DAY / pd.Timedelta(milliseconds=1) * (1 if len(lc) < 15 else 7))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[start] + list(lc["date"]), y=[0] + list(lc["perfect"].cumsum()), mode="lines+markers",
                             name="Perfect foresight", line=dict(color=BEIGE, width=2, dash="dot"),
                             hovertemplate="%{y:,.0f} €"))
    cum_lines(fig, lc, [start] + list(lc["date"]), m, markers=True)
    fig.update_yaxes(ticksuffix=" €", rangemode="tozero")
    fig.update_xaxes(**x_axis)
    pnl_chart = style(fig, 320)

    fig = go.Figure(go.Bar(x=lv["date"], y=lv["realized"], width=0.6 * DAY / pd.Timedelta(milliseconds=1),
                           marker=dict(color=np.where(lv["realized"] < 0, RED, GREEN), cornerradius=4),
                           hovertemplate="%{x|%d %b}: %{y:,.0f} €<extra></extra>"))
    fig.update_yaxes(ticksuffix=" €")
    fig.update_xaxes(**x_axis)
    daily_chart = style(fig, 220)

    cmp_html = compare_table(live_cmp, False, m) if live_cmp is not None else "<p class='note'>Starts after the first day.</p>"

    live["P&L"] = f"""
<div class='kpis'>
{kpi(f"P&L since launch, after costs ({label})", eur(pnl.iloc[-1]) if len(lv) else "-", f"{len(lv)} days" if len(lv) else "", GREEN)}
{kpi("Last day", eur(lv['realized'].iloc[-1]) if len(lv) else "-", f"{lv['date'].iloc[-1]:%a %d %b}" if len(lv) else "", ACCENT)}
{kpi("Share of perfect foresight", f"{lv['realized'].sum() / lv['perfect'].sum():.0%}" if len(lv) else "-", f"backtest {bt_share:.0%}", TEAL)}
{kpi("Loss days", f"{int((lv['realized'] < 0).sum())} of {len(lv)}", f"deepest drawdown {eur(drawdown)}", RED)}
</div>
<div class='grid2'>
<div>{card("P&L since launch, added up", pnl_chart)}{card(f"P&L per day ({label})", daily_chart)}</div>
<div>{card("Each forecast, the same battery", cmp_html)}</div>
</div>"""

    # backtest track record
    bt = done[~done["live"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bc["date"], y=bc["perfect"].cumsum(), mode="lines", line=dict(color=BEIGE, width=2),
                             name="Perfect foresight", hovertemplate="%{y:,.0f} €"))
    cum_lines(fig, bc, bc["date"], m, markers=False)
    fig.update_yaxes(ticksuffix=" €")
    track_chart = style(fig, 380)

    month = bt.groupby(bt["date"].dt.to_period("M")).agg(realized=("realized", "sum"), perfect=("perfect", "sum"))
    fig = go.Figure(go.Bar(x=month.index.strftime("%b %Y"), y=month["realized"] / month["perfect"] * 100,
                           marker=dict(color=COLORS[m], cornerradius=4), width=0.6,
                           hovertemplate="%{x}: %{y:.0f}% of perfect<extra></extra>"))
    fig.update_yaxes(ticksuffix="%", range=[0, 105])
    month_chart = style(fig, 260)

    n = len(bt)
    back = {
        "Track record": f"""
<div class='kpis'>
{kpi(f"Share of perfect foresight ({label})", f"{bt['realized'].sum() / bt['perfect'].sum():.0%}", f"{n} days", ACCENT)}
{kpi("Earned in total, after costs", eur(bt['realized'].sum()), f"{eur(bt['realized'].mean())} a day, before costs {eur(bt['gross'].sum())}", GREEN)}
{kpi("Per MW a year", f"{bt['realized'].mean() * 365 / 1000:,.0f} k€", f"the usual way to quote battery revenue. Day to day ± {eur(bt['realized'].std())}", TEAL)}
{kpi("Days with a loss", str(int((bt['realized'] < 0).sum())), f"Worst: {eur(bt['realized'].min())}", RED)}
</div>
{card("What the battery would have earned after costs, added up", track_chart)}
{card("Each forecast, the same battery", compare_table(bt_cmp, True, m) + "<p class='note'>Difference to the ensemble "
      "per day, p: Newey-West, Holm for the three.</p>")}
{card(f"Share of perfect foresight by month ({label})", month_chart)}""",
    }
    return live, back, {"lv": lv, "pnl": pnl, "n": n}


pages = {m: model_pages(m) for m in MODELS}
ens = pages["ensemble"][2]

bt_dates = cmp_days.loc[~cmp_days["live"], "date"]
bt_span = f"{bt_dates.min():%d %b %Y} to {bt_dates.max():%d %b %Y}"

now = datetime.now(timezone.utc)
updated = now.strftime("%d %b %Y %H:%M UTC")
built = now.strftime("%Y-%m-%dT%H:%M:%SZ")
per_model = lambda page, tab: {m: pages[m][page][tab] for m in MODELS}

live_tabs = {
    "Plan": per_model(0, "Plan"),
    "P&L": per_model(0, "P&L"),
    "Method": f"""
{card("How it works", f'''
<p>A simulated battery, no physical asset. Each day it is planned on one of my
<a href="https://codeberg.org/jacobazu/dk1-price-forecasting">DK1 price forecasts</a>, made before the noon auction, and
scored at the real day-ahead prices. Pick the forecast at the top; the ensemble is the default.</p>
<p>The plan is a mixed-integer program: 2 MWh / 1 MW, 90% round trip, one cycle a day. It includes the Nord Pool fee and
{WEAR:.0f} €/MWh wear, so it only trades when the spread pays for them. No grid tariffs or taxes.</p>
<p>The P&L counts from {LAUNCH:%d %b %Y}.</p>''')}""",
}

# what does it cost to help energinet? opportunity/RULES.md, results from opportunity/opportunity.py
op = pd.read_csv("opportunity/results/daily.csv", parse_dates=["date"])
op_h = pd.read_csv("opportunity/results/hourly.csv").groupby("hour")[["lost", "aFRR up"]].mean()
op_m, op_t = nw_t(op["split day"] - op["whole day"])
op_mwh = op[["MWh FCR", "MWh aFRR up", "MWh mFRR up"]].mean()
fig = go.Figure()
fig.add_trace(go.Bar(x=op_h.index, y=op_h["lost"], name="Day-ahead profit given up", marker_color=BEIGE,
                     hovertemplate="%{x}:00 given up %{y:.0f} €<extra></extra>"))
fig.add_trace(go.Scatter(x=op_h.index, y=op_h["aFRR up"], name="aFRR up pays", mode="lines+markers",
                         line=dict(color=TEAL, width=2.5, shape="spline"), marker=dict(size=6),
                         hovertemplate="%{x}:00 aFRR up pays %{y:.0f} €<extra></extra>"))
fig.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)])
fig.update_yaxes(ticksuffix=" €")
op_chart = style(fig, 340)
op_span = f"{op['date'].min():%d %b %Y} to {op['date'].max():%d %b %Y}"

backtest_tabs = {
    "Track record": per_model(1, "Track record"),
    "Helping Energinet": f"""
<div class='kpis'>
{kpi("Split day", eur(op['split day'].mean()), "a day, capacity chosen at 07:15, day-ahead at 10:30", GREEN)}
{kpi("Whole day, one market", eur(op['whole day'].mean()), "a day, the market that paid most the day before", INK)}
{kpi("Day-ahead only", eur(op['day-ahead only'].mean()), "a day, after fees and wear", ACCENT)}
{kpi("Held for Energinet", f"{op_mwh.sum():.0f} MW-hours", f"a day: FCR {op_mwh['MWh FCR']:.0f}, aFRR {op_mwh['MWh aFRR up']:.0f}, mFRR {op_mwh['MWh mFRR up']:.0f}", TEAL)}
</div>
<div class='grid2'>
{card(f"What 1 MW of aFRR up costs, by hour of day, {op_span}", op_chart +
      "<p class='note'>Bars: the day-ahead profit lost by keeping 1 MW and 1 MWh free for Energinet in that hour, "
      "worked out on the real prices. Line: what aFRR up paid for that hour. Where the line is above the bar, "
      "helping Energinet pays more than trading.</p>")}
{card("How it works", f'''
<p>Rules: <a href="https://codeberg.org/jacobazu/dk1-battery-trade/src/branch/main/opportunity/RULES.md">RULES.md</a>.</p>
<p>At 07:15 the day before, before Energinet's capacity auctions close, a linear program chooses each hour's capacity
for FCR, aFRR up and mFRR up. The price forecast isn't out yet, so it uses what is known: today's day-ahead and reserve
prices. At 10:30 the price forecast plans day-ahead trading in the power and charge left. Both are paid the real prices.</p>
<p>A first version chose the capacity on the 10:30 forecast, which isn't out at 07:15. It gave
{eur(op['split, forecast at 07:15 (not possible)'].mean())} a day; the honest version gives {eur(op['split day'].mean())}.</p>
<p>Holding capacity needs charge: a full hour for aFRR and mFRR, 15 minutes each way for FCR.</p>
<p>The split day beats one market a day by {eur(op_m)} a day (Newey-West t = {op_t:.1f}). Price taker, and no
activation energy or its wear.</p>''')}
</div>""",
}


def render(title, tabs, link, foot=""):
    nav = "".join(f"<button data-tab='t{i}'{' class=active' if i == 0 else ''}>{k}</button>"
                  for i, k in enumerate(tabs))
    # a tab is the same for every forecast, or one block per forecast
    blocks = lambda v: v if isinstance(v, str) else "".join(f"<div class='m m-{m}'>{v[m]}</div>" for m in MODELS)
    cls = lambda i, v: " ".join(c for c in ["active" if i == 0 else "", "shared" if isinstance(v, str) else ""] if c)
    panes = "".join(f"<section id='t{i}' class='{cls(i, v)}'>{blocks(v)}</section>"
                    for i, v in enumerate(tabs.values()))
    picker = "".join(f"<button data-model='{m}'{' class=active' if m == 'ensemble' else ''}>{LABELS[m]}</button>"
                     for m in MODELS)
    show = " ".join(f"body[data-model={m}] .m-{m} {{ display: block; }}" for m in MODELS)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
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
  header .links {{ margin-left: auto; font-size: 14px; display: flex; align-items: center; gap: 18px; padding-bottom: 11px; }}
  header .links a {{ color: {GREY}; text-decoration: none; }}
  header .links a:hover {{ color: {INK}; }}
  header .links svg {{ display: block; fill: {GREY}; }}
  main {{ max-width: 1240px; margin: 0 auto; padding: 22px 24px 32px; }}
  .models {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 18px; margin: 0 0 26px; font-size: 14px; }}
  .models span {{ color: {GREY}; }}
  .models button {{ font: 14px {FONT}; color: {GREY}; background: none; border: 0; padding: 0; cursor: pointer; }}
  .models button:hover {{ color: {INK}; }}
  .models button.active {{ color: {INK}; text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 5px; }}
  .m {{ display: none; }}
  {show}
  section {{ display: none; }}
  section.active {{ display: block; }}
  .card {{ margin: 0 0 36px; min-width: 0; }}
  .card-title {{ font-size: 16px; font-weight: 600; margin: 0 0 8px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px 36px; margin: 0 0 36px; }}
  .kpis .card {{ margin: 0; }}
  .kpi-label {{ color: {GREY}; font-size: 14px; }}
  .kpi-value {{ font-size: 28px; line-height: 1.25; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ color: {GREY}; font-size: 13.5px; }}
  .grid2 {{ display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: 0 44px; }}
  .grid2 > * {{ min-width: 0; }}
  .grid2.even {{ grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }}
  .plain-day {{ color: {GREY}; font-size: 13px; }}
  .plain-text {{ font-size: 20px; margin: 2px 0 6px; }}
  .big {{ display: flex; gap: 12px 48px; align-items: flex-end; flex-wrap: wrap; }}
  .big span {{ display: block; color: {GREY}; font-size: 14px; }}
  .big b {{ font-size: 34px; font-weight: 400; font-variant-numeric: tabular-nums; line-height: 1.15; }}
  .big .strip {{ margin-left: auto; }}
  .pill {{ font-size: 14px; margin: 0 0 16px; }}
  .pill.red {{ color: #991b1b; }}
  .key {{ color: {GREY}; font-size: 12px; margin-top: 10px; display: flex; align-items: center; gap: 6px; }}
  .key .kd {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .key .kb {{ width: 22px; height: 6px; border-radius: 3px; background: #e7e5e4; display: inline-block; margin-left: 8px; }}
  .key .kd + .kb, .key .kb + .kd {{ margin-left: 8px; }}
  .check {{ color: {GREY}; font-size: 14px; }}
              border: 2px solid #ffffff; }}
  @media (max-width: 900px) {{ .grid2, .grid2.even {{ grid-template-columns: 1fr; }} header .links {{ margin-left: 0; }} }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 7px 8px 7px 0; border-bottom: 1px solid {LINE}; }}
  th {{ color: {GREY}; font-weight: 500; font-size: 13px; }}
  tr.sel td {{ font-weight: 600; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  p {{ color: #44403c; }}
  .note {{ color: {GREY}; font-size: 13.5px; max-width: 80ch; }}
  a {{ color: {AQUA}; text-underline-offset: 2px; }}
  footer {{ max-width: 1240px; margin: 0 auto; padding: 0 24px 28px; color: {GREY}; font-size: 13px; }}
  footer p {{ color: {GREY}; margin: 0 0 4px; max-width: 80ch; }}
  .stale {{ position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; background: #fef2f2; color: #991b1b;
           border-top: 1px solid #fecaca; font-size: 14px; padding: 10px 20px; text-align: center; }}
</style>
</head>
<body data-model="ensemble">
<header><h1>{title}</h1><nav>{nav}</nav>
<span class="links"><a href="https://jacobq.dk/">jacobq.dk</a>{link}<a href="https://codeberg.org/jacobazu/dk1-battery-trade" aria-label="Codeberg">{CODE_ICON}</a></span></header>
<main><div class="models"><span>Forecast</span>{picker}</div>{panes}</main>
<footer>{foot}<p>Updated {updated}</p></footer>
<div id="stale" class="stale" data-built="{built}" hidden></div>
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
const resize = () => {{
  document.querySelector(".models").style.display = document.querySelector("section.active.shared") ? "none" : "";
  document.querySelectorAll("section.active .plotly-graph-div").forEach(g => {{ if (g.offsetParent) Plotly.Plots.resize(g); }});
}};
// a link can open one tab: backtest.html#tab-t3
const hashTab = () => {{
  const b = document.querySelector(`nav button[data-tab="${{location.hash.replace("#tab-", "")}}"]`);
  if (b && location.hash.startsWith("#tab-")) b.click();
}};
window.addEventListener("hashchange", hashTab);
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {{
  document.querySelectorAll("nav button, section").forEach(e => e.classList.remove("active"));
  b.classList.add("active");
  document.getElementById(b.dataset.tab).classList.add("active");
  resize();
}});
// remember the chosen forecast
const pick = m => {{
  document.body.dataset.model = m;
  document.querySelectorAll(".models button").forEach(b => b.classList.toggle("active", b.dataset.model === m));
  try {{ localStorage.setItem("battery-model", m); }} catch (e) {{}}
  resize();
}};
document.querySelectorAll(".models button").forEach(b => b.onclick = () => pick(b.dataset.model));
let saved = null;
try {{ saved = localStorage.getItem("battery-model"); }} catch (e) {{}}
if (saved && document.querySelector(`.models button[data-model="${{saved}}"]`)) pick(saved);
hashTab();
resize();
</script>
</body>
</html>
"""


# live split day: capacity saved each morning before 07:30 by opportunity/live.py, scored when the day is over
# buy and sell as on the plan tab
SPLIT = {"FCR": "#5b8a1a", "aFRR up": "#b32640", "mFRR up": INK, "sell": ACCENT, "buy": TEAL, "idle": LINE}


def split_days(caps):
    """each saved day: capacity (saved before the auctions) and the day-ahead plan in what is left, on the saved
    price forecast, the same plan live.py scores. a day whose forecast isn't out yet has no plan"""
    from opportunity.opportunity import PRODUCTS, plan
    from data import load_live
    lv = load_live(caps["date"].min() - pd.Timedelta(days=1))
    out = {}
    for d, g in caps.groupby("date"):
        cap = g.sort_values("hour")[PRODUCTS].to_numpy(dtype=float)
        f = lv[lv.date == d].sort_values("hour")
        q = soc = None
        if len(f) == 24 and f.ensemble.notna().all():
            q, _, soc = plan(f.ensemble.to_numpy(), None, fix=cap, soc=True)
            q = np.where(np.abs(q) < 1e-6, 0, q)
        miss = g["missing"].dropna() if "missing" in g else pd.Series(dtype=str)
        out[d] = {"cap": cap, "q": q, "soc": soc, "made": g["made_utc"].iloc[0], "missing": miss.iloc[0] if len(miss) else "",
                  "backfill": g["kind"].iloc[0] == "backfill"}
    return out


def day_chart(x):
    """one day's 1 MW hour by hour: held for energinet, sold, bought; and the charge"""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    h = list(range(24))
    for i, k in enumerate(["FCR", "aFRR up", "mFRR up"]):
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


def days_strip(days, scored):
    """every day as a row of 24 hours, coloured by what most of the 1 MW did"""
    keys = list(SPLIT)
    names, z, txt = [], [], []
    for d in pd.date_range(min(days), max(days))[::-1]:
        if d not in days:   # nothing saved that morning
            names.append(f"{d:%a %d %b}   not saved"); z.append([None] * 24); txt.append(["nothing saved"] * 24)
            continue
        x = days[d]
        q = x["q"] if x["q"] is not None else np.zeros(24)
        parts = np.column_stack([x["cap"], np.clip(q, 0, None), np.clip(-q, 0, None)])
        top = np.where(parts.max(axis=1) < 0.05, 5, parts.argmax(axis=1))
        s = scored.get(d)
        names.append(f"{d:%a %d %b}{' *' if x['backfill'] else ''}{' no FCR' if x['missing'] else ''}   "
                     + (eur(s) if s is not None else "not scored"))
        z.append(top.tolist())
        txt.append([", ".join(f"{k} {v:.2f}" for k, v in zip(keys[:5], parts[h]) if v >= 0.01) or "idle" for h in range(24)])
    n = len(keys)
    scale = [[s, SPLIT[keys[i]]] for i in range(n) for s in (i / n, (i + 1) / n)]
    fig = go.Figure(go.Heatmap(z=z, y=names, x=list(range(24)), text=txt, zmin=-0.5, zmax=n - 0.5, colorscale=scale,
                               showscale=False, xgap=2, ygap=4, hovertemplate="%{x}:00, %{text} MW<extra>%{y}</extra>"))
    for k in keys:   # legend
        fig.add_trace(go.Bar(x=[None], y=[None], name=k, marker_color=SPLIT[k], showlegend=True))
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=[f"{v:02d}:00" for v in range(0, 24, 3)])
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", color=INK)
    out = style(fig, 90 + 34 * len(names))
    return out


def live_split():
    # live files and the backfilled days (opportunity/backfill.py), read apart and starred
    def both(name):
        fs = [pd.read_csv(f"opportunity/{name}{tail}.csv", parse_dates=["date"]).assign(kind=kind)
              for tail, kind in (("", "live"), ("_backfill", "backfill")) if Path(f"opportunity/{name}{tail}.csv").exists()]
        return pd.concat(fs, ignore_index=True) if fs else None
    caps, s0 = both("live_capacity"), both("live_scored")
    # a live day made again later (fcr back) stays live in the strip; the remake is only a row in the table
    if caps is not None and "remake" in caps:
        caps = caps[caps["remake"].fillna(False).astype(bool) == False]  # noqa: E712
    if s0 is not None:
        s0 = s0.assign(remake=s0["remake"].fillna(False).astype(bool) if "remake" in s0 else False)
    parts = []
    if caps is not None and len(caps):
        days = split_days(caps)
        # the latest day with its trades planned; a day saved this morning gets them once the price forecast is out
        d = max([k for k in days if days[k]["q"] is not None], default=max(days)); x = days[d]
        note = ("Up: held for Energinet and sold day-ahead, at most 1 MW together. Down: bought day-ahead. "
                "The held power is chosen before Energinet's 07:30 auctions on what is known then; the trades are "
                "planned on the saved price forecast in what is left.")
        if x["q"] is None:
            note += " The price forecast for this day isn't out yet, so only the held power is shown."
        if x["missing"]:
            note += f" Energinet published no {x['missing']} prices that morning, so {x['missing']} was left out."
        parts.append(card(f"{d:%A %d %b}, hour by hour", day_chart(x) + f"<p class='note'>{note}</p>"))
        one = s0[~s0["remake"]] if s0 is not None else None   # the strip shows the day as saved, not its remake
        scored = dict(zip(one["date"], one["split day"])) if one is not None and len(one) else {}
        parts.append(card("Every day so far", days_strip(days, scored) +
                          "<p class='note'>What most of the 1 MW did each hour. Right of the date: the day paid at the real "
                          "prices. * Backfilled. No FCR: Energinet published no FCR price that morning.</p>"))
    else:
        parts.append(card("Capacity", "<p class='note'>The first choice is saved before 07:30 on 13 Nov 2026, "
                                       "for 14 Nov.</p>"))
    s_ = s0
    if s_ is not None and len(s_):
        s_ = s_.assign(missing=s_["missing"].fillna("") if "missing" in s_ else "").sort_values("date")
        lv_, bf_ = s_[s_["kind"] == "live"], s_[(s_["kind"] == "backfill") & ~s_["remake"]]
        rows = "".join(f"<tr><td>{r.date:%d %b}{' *' if r['kind'] == 'backfill' else ''}"
                       f"{' remade with FCR' if r['remake'] else ''}{' no FCR' if r['missing'] else ''}</td>"
                       f"<td class='n'>{eur(r['capacity part'])}</td>"
                       f"<td class='n'>{eur(r['day-ahead part'])}</td><td class='n'><b>{eur(r['split day'])}</b></td>"
                       f"<td class='n'>{eur(r['day-ahead only'])}</td></tr>" for _, r in s_.iloc[::-1].iterrows())
        n = len(lv_)
        kp = f"""<div class='kpis'>
{kpi("Split day, live", eur(lv_['split day'].mean()) if n else "–", f"a day, {n} live day{'' if n == 1 else 's'}", GREEN)}
{kpi("Day-ahead only, live", eur(lv_['day-ahead only'].mean()) if n else "–", "a day, same days", ACCENT)}
{kpi("Split day, backfilled *", eur(bf_['split day'].mean()) if len(bf_) else "–", f"a day, {len(bf_)} days made afterwards", GREY)}
{kpi("Day-ahead only, backfilled *", eur(bf_['day-ahead only'].mean()) if len(bf_) else "–", "a day, same days", GREY)}
</div>"""
        parts.append(card("Each day, paid at the real prices", "<table><tr><th>Day</th><th class='n'>Capacity</th>"
                          "<th class='n'>Day-ahead part</th><th class='n'>Split day</th><th class='n'>Day-ahead only</th>"
                          f"</tr>{rows}</table>"
                          + ("<p class='note'>* Backfilled: made afterwards by the same rules, only from forecasts and "
                             "prices out before each morning, kept in their own files "
                             "(opportunity/live_capacity_backfill.csv). The other days were saved before Energinet's "
                             "auctions and never changed. Remade with FCR: a live day saved without FCR, made again "
                             "once Energinet's FCR prices were back (RULES.md); the live row stays as saved and counts, "
                             "the remake doesn't.</p>" if len(bf_) else "")
                          + ("<p class='note'>No FCR: Energinet published no FCR price that morning, so FCR was left "
                             "out that day.</p>" if (s_["missing"] != "").any() else "")))
    else:
        kp = ""
        parts.append(card("Each day, paid at the real prices", "<p class='note'>Starts when the first day is over.</p>"))
    return kp + "".join(parts) + (
        "<p class='note'>Paper trading, same rules as the backtest "
        "(<a href='https://codeberg.org/jacobazu/dk1-battery-trade/src/branch/main/opportunity/RULES.md'>RULES.md</a>, "
        "<a href='backtest.html'>backtest tab Helping Energinet</a>). Price taker, no activation energy.</p>")


def finding():
    """one line for the bottom of the main page: what the split day earned in the backtest"""
    split, one, da = (op[c].mean() for c in ["split day", "whole day", "day-ahead only"])
    tab = "Helping Energinet"
    return (f"<p>Backtest, {op_span}: split between day-ahead and Energinet's reserves the battery earned "
            f"{eur(split)} a day, in one market a day {eur(one)}, in day-ahead only {eur(da)} "
            f"(<a href='backtest.html#tab-t{list(backtest_tabs).index(tab)}'>{tab}</a>).</p>")


live_tabs = {k: v for k, v in [*[(k, v) for k, v in live_tabs.items() if k != "Method"],
                                ("Helping Energinet", live_split()), ("Method", live_tabs["Method"])]}

Path("docs").mkdir(exist_ok=True)
Path("docs/index.html").write_text(
    render("DK1 battery trading", live_tabs, "<a href='backtest.html'>Backtest</a>",
           finding()), encoding="utf-8")
Path("docs/backtest.html").write_text(
    render("DK1 battery trading: backtest", backtest_tabs,
           "<a href='index.html'>Live page</a>",
           f"<p>Backtest, {bt_span}. Each day was planned on a forecast made without that day's prices, but the "
           f"forecasts were made afterwards. The live P&L is on the <a href='index.html'>main page</a>.</p>"),
    encoding="utf-8")
print(f"docs/index.html: {len(ens['lv'])} live days, P&L {eur(ens['pnl'].iloc[-1]) if len(ens['lv']) else '-'} "
      f"(ensemble), next plan {latest:%d %b %Y}")
print(f"docs/backtest.html: {ens['n']} backtest days")
# summary for the desk page (jacobq.dk/desk), which pulls every project into one book
d_all = runs["ensemble"]
d_done = d_all.dropna(subset=["realized"])
d_live, d_next = d_done[d_done["live"]], d_all.iloc[-1]
planned = d_next["date"] == latest and pd.isna(d_next["realized"])
if planned:
    qn = np.where(np.abs(d_next["q"]) < 1e-6, 0, d_next["q"])
    position = f"Buy {hours(windows(qn < 0))}, sell {hours(windows(qn > 0))}" if (qn != 0).any() else "No trade"
share_live = d_live["realized"].sum() / d_live["perfect"].sum()
d_bt = d_done[~d_done["live"]]
share_bt = d_bt["realized"].sum() / d_bt["perfect"].sum()
desk = {
    "name": "Battery, day-ahead", "url": "https://jacobq.dk/dk1-battery-trade/",
    "updated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
    "status": {"ok": bool(planned), "text": f"Plan for {latest:%a %d %b} saved" if planned else f"No plan for {latest:%a %d %b}"},
    "tomorrow": {"date": f"{latest:%Y-%m-%d}", "position": position, "expected": round(float(d_next["expected"]))}
    if planned else None,
    "pnl": {"dates": d_live["date"].dt.strftime("%Y-%m-%d").tolist(), "daily": d_live["realized"].round(2).tolist(),
            "expected": d_live["expected"].round(2).tolist()},
    # tomorrow hour by hour: MWh (+ sell, - buy) and the forecast price
    "plan": {"q": np.round(qn, 2).tolist(), "price": np.round(d_next["f"], 1).tolist()} if planned else None,
    # x on a scale from lo to hi, aim marks the promise; the desk page draws each as a bar
    # the aim is the backtest's share
    "checks": [{"name": "Of perfect foresight", "value": f"{share_live:.0%}", "x": round(100 * share_live, 1),
                "aim": round(100 * share_bt), "lo": 50, "hi": 100,
                "light": "green" if share_live >= share_bt - 0.05 else "amber"}],
}
Path("docs/desk.json").write_text(json.dumps(desk, ensure_ascii=False), encoding="utf-8")
