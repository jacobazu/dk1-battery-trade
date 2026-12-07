"""Battery dashboard: docs/index.html (live), docs/backtest.html and docs/value.html. Runs daily."""
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import binom

from battery import SETUP, battery_schedule
from costs import FEE, WEAR, cost_of, costs
from data import MODELS, load_all, wide
from risk import ALPHA, error_matrix, error_scenarios, ewma_vol, has_history, nw_test, tail_stats
from reserves import nw_t
from risk_view import odds, plain_line, promise_chart, promise_strip, surprise_groups, surprise_scatter, ticket, trade_chart
from stress import stress_tests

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


def kupiec_p(misses, n, alpha=ALPHA):
    """Exact binomial p-value for the number of days below the floor, as in R."""
    def lr(x):
        p = x / n
        ll = lambda a, b: 0 if a == 0 else a * np.log(b)
        return -2 * (ll(n - x, 1 - alpha) + ll(x, alpha) - ll(n - x, 1 - p) - ll(x, p))
    obs = lr(misses)
    return sum(binom.pmf(x, n, alpha) for x in range(n + 1) if lr(x) >= obs - 1e-9)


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
    """Every day with enough past errors: the plan on forecast m, its risk and what it earned."""
    dates, E = error_matrix(fc, m)
    sig = ewma_vol(E)
    F, A = wide(fc, m), wide(fc, "actual")
    rows = []
    for i in range(len(dates)):
        if np.isnan(F[i]).any() or not has_history(dates, E, i):
            continue
        f, a = F[i], A[i]
        q = battery_schedule(f, costs=COSTS)
        S = error_scenarios(dates, E, sig, i)
        cost = cost_of(q, COSTS)
        st = tail_stats(f @ q + S @ q - cost)
        known = not np.isnan(a).any()
        qp = battery_schedule(a, costs=COSTS) if known else None
        rows.append({"date": pd.Timestamp(dates[i]), "live": pd.Timestamp(dates[i]) >= LAUNCH,
                     "expected": st["expected"], "floor": st["floor"], "cost": cost,
                     "gross": a @ q if known else np.nan,
                     "realized": a @ q - cost if known else np.nan,
                     "perfect": a @ qp - cost_of(qp, COSTS) if known else np.nan,
                     "q": q, "f": f, "S": S})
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
    """Plan, P&L and stress tests (live page), track record and risk (backtest page) for forecast m."""
    days, label = runs[m], LABELS[m]
    done = days.dropna(subset=["realized"])
    nxt = days.iloc[-1]
    live = {}

    # tomorrow
    if nxt["date"] == latest:
        f, q, S = nxt["f"], nxt["q"], nxt["S"]
        q = np.where(np.abs(q) < 1e-6, 0, q)
        lo, hi = np.percentile(f + S, 5, axis=0), np.percentile(f + S, 95, axis=0)
        stress = {k: v - nxt["cost"] for k, v in stress_tests(f, q, S).items()}
        worst_name, worst_val = min(stress.items(), key=lambda kv: kv[1])

        x, step = np.arange(24) + 0.5, np.arange(25)
        ticks = dict(range=[0, 24], tickvals=list(range(0, 25, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 25, 3)])
        fig, L = trade_chart(f, q, S, nxt["cost"], label, windows)
        # once nord pool has published the day's prices (about 13:00 the day before), they go on top of the forecast
        a_next = fc[fc["date"] == latest].sort_values("hour")["actual"].to_numpy()
        if len(a_next) == 24 and not np.isnan(a_next).any():
            fig.add_trace(go.Scatter(x=np.arange(24) + 0.5, y=a_next, mode="markers", name="Actual price",
                                     marker=dict(size=7, color="#ffffff", line=dict(color=INK, width=1.8)),
                                     hovertemplate="Actual %{y:.0f} €/MWh<extra></extra>"), row=1, col=1)
        fig.update_layout(legend=dict(y=-0.08))
        plan_chart = style(fig, 440, top=30)
        p_loss = float((L["profit"] < 0).mean())

        fig = go.Figure()
        fig.add_trace(go.Bar(x=x[q < 0], y=q[q < 0], marker=dict(color=TEAL, cornerradius=4), width=0.6, name="Buy",
                             hovertemplate="Buy %{y:.2f} MWh<extra></extra>"))
        fig.add_trace(go.Bar(x=x[q > 0], y=q[q > 0], marker=dict(color=ACCENT, cornerradius=4), width=0.6, name="Sell",
                             hovertemplate="Sell %{y:.2f} MWh<extra></extra>"))
        fig.add_trace(go.Scatter(x=step, y=battery_fill(q), mode="lines", line=dict(color=GREY, width=2), name="Stored",
                                 hovertemplate="Stored %{y:.2f} MWh<extra></extra>"))
        fig.update_xaxes(**ticks)
        fig.update_yaxes(title_text="MWh", range=[-1.2, 2.2])
        fill_chart = style(fig, 220)

        order_ticket = ticket(f, q, L, nxt["cost"], hours, windows)

        names = ["Expected", "1 day in 20 below"] + list(stress)
        vals = [nxt["expected"], nxt["floor"]] + list(stress.values())
        fig = go.Figure(go.Bar(y=names, x=vals, orientation="h",
                               marker=dict(color=[RED if v < 0 else BEIGE for v in vals], cornerradius=4),
                               text=[eur(v) for v in vals], textposition="outside", cliponaxis=False, width=0.6,
                               hovertemplate="%{y}: %{x:.0f} €<extra></extra>"))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(ticksuffix=" €", zeroline=True, zerolinecolor=BEIGE, showgrid=True, gridcolor=GRID)
        stress_chart = style(fig, 330)

        # the plan in words, how often a bad day really came, and the last settled day
        k_all, n_all = int((done["realized"] < done["floor"]).sum()), len(done)
        last = done.iloc[-1] if len(done) else None
        check = ("" if last is None else
                 f"<div class='check'>Last settled day, {last['date']:%a %d %b}: we expected {eur(last['expected'])}, "
                 f"a bad day {eur(last['floor'])}. It earned <b>{eur(last['realized'])}</b>"
                 f"{' (below the bad day)' if last['realized'] < last['floor'] else ''}.</div>")
        recent = done.tail(30)
        k30 = int((recent["realized"] < recent["floor"]).sum())
        pl = "<1%" if round(p_loss * 100) == 0 else f"{p_loss:.0%}"
        # what the plan earns at the real prices, once they are out; until then when they come
        actual_piece = (f"<div><span>at the actual prices</span><b style='color:{GREEN if nxt['realized'] >= 0 else RED}'>"
                        f"{eur(nxt['realized'])}</b></div>" if not np.isnan(nxt["realized"]) else
                        f"<div><span>actual prices</span><b style='color:{GREY}'>at 13:00</b></div>")
        live["Plan"] = f"""
<div class='card plain'>
<div class='big'><div><span>{day}, expected</span><b>{eur(nxt['expected'])}</b></div>
<div><span>bad day (1 in 20)</span><b style='color:{RED}'>{eur(nxt['floor'])}</b></div>
{actual_piece}
<div class='strip'><span>last {len(recent)} days, {k30} below the bad day</span>{promise_strip(recent)}</div></div>
</div>
<div class='grid2'>
{card(f"The trade and its risk ({label})", plan_chart + fill_chart)}
{card("Order ticket", order_ticket)}
</div>"""
        live["Stress tests"] = f"""
{card(f"What {day} earns on the {label} plan if it goes like this", stress_chart)}
"""
    else:
        live["Plan"] = live["Stress tests"] = card(f"No {label} forecast for {day}",
                                                   "<p class='note'>The model didn't run for this day. Pick another "
                                                   "forecast at the top.</p>")
    live["Plan"] = missing + live["Plan"]

    # live: every day traded on a live forecast since launch
    lv = done[done["live"]]
    bt_all = done[~done["live"]]
    bt_share, bt_n = bt_all["realized"].sum() / bt_all["perfect"].sum(), len(bt_all)
    pnl = lv["realized"].cumsum()
    drawdown = (pnl - np.maximum.accumulate(np.r_[0, pnl.to_numpy()])[1:]).min() if len(lv) else 0.0
    lv_miss = int((lv["realized"] < lv["floor"]).sum())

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

    live_rows = "".join(
        f"<tr><td>{r.date:%a %d %b}</td><td class='n'>{eur(r.expected)}</td><td class='n'>{eur(r.floor)}</td>"
        f"<td class='n'>{eur(r.cost)}</td><td class='n'><b>{eur(r.realized)}</b></td><td class='n'>{eur(r.perfect)}</td>"
        f"<td>{'below the floor' if r.realized < r.floor else ''}</td></tr>"
        for r in lv.iloc[::-1].itertuples())
    promise_live = style(promise_chart(lv), 300) if len(lv) else "<p class='note'>Starts after the first day.</p>"
    cmp_html = compare_table(live_cmp, False, m) if live_cmp is not None else "<p class='note'>Starts after the first day.</p>"

    live["P&L"] = f"""
<div class='kpis'>
{kpi(f"P&L since launch, after costs ({label})", eur(pnl.iloc[-1]) if len(lv) else "-", f"{len(lv)} days" if len(lv) else "", GREEN)}
{kpi("Last day", eur(lv['realized'].iloc[-1]) if len(lv) else "-", f"{lv['date'].iloc[-1]:%a %d %b}" if len(lv) else "", ACCENT)}
{kpi("Share of perfect foresight", f"{lv['realized'].sum() / lv['perfect'].sum():.0%}" if len(lv) else "-", f"backtest {bt_share:.0%}", TEAL)}
{kpi("Bad days (below the 1 in 20 case)", f"{lv_miss} of {len(lv)}", f"aim about {0.05 * len(lv):.0f}, drawdown {eur(drawdown)}", RED)}
</div>
<div class='grid2'>
<div>{card("P&L since launch, added up", pnl_chart)}{card(f"P&L per day ({label})", daily_chart)}</div>
<div>{card("Each forecast, the same battery", cmp_html)}
{card(f"Each day: expected down to a bad day, and what it earned ({label})", promise_live)}</div>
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

    # backtest risk
    miss = bt["realized"] < bt["floor"]
    risk_chart = style(promise_chart(bt), 380)
    scatter_chart = style(surprise_scatter(bt), 380)
    fig, grp, cuts = surprise_groups(bt)
    groups_chart = style(fig, 380)
    grp_rows = "".join(f"<tr><td>{g}</td><td class='n'>{v['n']}</td><td class='n'>{v['near']:.0%}</td>"
                       f"<td class='n'>{v['below']:.1%}</td></tr>" for g, v in grp.items())

    n, k = len(bt), int(miss.sum())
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
        "Risk": f"""
<div class='kpis'>
{kpi(f"Days below the 1 in 20 floor ({label})", f"{k / n:.1%}", f"{k} of {n} days, target 5%", RED)}
{kpi("Kupiec test", f"p = {kupiec_p(k, n):.2f}", "Is the share of days below the floor 5%?", GREY)}
{kpi("Average expected", eur(bt['expected'].mean()), "Per day", GREEN)}
{kpi("Average earned", eur(bt['realized'].mean()), "Per day", ACCENT)}
</div>
{card("Each day: expected down to a bad day, and what it earned (red: below)", risk_chart)}
<div class='grid2 even'>
{card("Risk taken vs what happened", scatter_chart + "<p class='note'>Below the dotted line: worse than the bad day."
      "</p>")}
{card("Surprise on calm, normal and risky days", groups_chart + "<table><tr><th>Days</th><th class='n'>Days</th>"
      f"<th class='n'>Within ±25 € of plan</th><th class='n'>Below the bad day</th></tr>{grp_rows}</table>"
      f"<p class='note'>A third of the days each. Calm: a bad day at most {cuts[0]:.0f} € below expected, risky: over "
      f"{cuts[1]:.0f} €.</p>")}
</div>""",
    }
    return live, back, {"lv": lv, "pnl": pnl, "n": n}


pages = {m: model_pages(m) for m in MODELS}
ens = pages["ensemble"][2]

# fees and wear, from cost_backtest.py (ensemble plan)
bt_dates = cmp_days.loc[~cmp_days["live"], "date"]
bt_span = f"{bt_dates.min():%d %b %Y} to {bt_dates.max():%d %b %Y}"
cs = pd.read_csv("results/cost_summary.csv")
case_names = {"none": "No costs", "main": f"Fee + wear {WEAR:.0f} €/MWh", "wear 10": "Fee + wear 10 €/MWh",
              "wear 40": "Fee + wear 40 €/MWh", "with tariffs": f"Fee + wear {WEAR:.0f} €/MWh + Energinet's tariffs"}
cost_rows = "".join(
    f"<tr><td>{case_names[r.case]}</td><td>{r.plan}</td><td class='n'>{eur(r.cost)}</td><td class='n'><b>{eur(r.net)}</b></td>"
    f"<td class='n'>{r.sold_per_day:.2f}</td><td class='n'>{r.days_no_trade}</td><td class='n'>{r.loss_days}</td>"
    f"<td class='n'>{'' if np.isnan(r.p) else f'{r.diff_per_day:+.2f} € (p {r.p:.3f})'}</td></tr>"
    for r in cs.itertuples())
main_after = cs[(cs["case"] == "main") & (cs["plan"] == "after the fact")].iloc[0]
main_in = cs[(cs["case"] == "main") & (cs["plan"] == "in the plan")].iloc[0]
gross_total = cs[cs["case"] == "none"].iloc[0]

# loss limit, from limit_backtest.py (ensemble plan)
lim = pd.read_csv("results/limit_summary.csv")
lim_rows = "".join(
    f"<tr><td>{'None' if r.limit == 'none' else str(r.limit) + ' €'}</td><td class='n'>{r.days_bound}</td>"
    f"<td class='n'>{(r.share_of_no_limit - 1) * 100:+.1f}%</td>"
    f"<td class='n'>{'' if r.limit == 'none' else ('< 0.001' if r.p < 0.001 else f'{r.p:.3f}')}</td>"
    f"<td class='n'>{r.loss_days}</td><td class='n'>{eur(r.worst_day)}</td></tr>"
    for r in lim.itertuples())
lim2 = lim[lim["limit"] != "none"]
fig = go.Figure(go.Bar(x=[f"{L} €" for L in lim2["limit"]], y=(lim2["share_of_no_limit"] - 1) * 100,
                       marker=dict(color=RED, cornerradius=4), width=0.5,
                       text=[f"{d} days" for d in lim2["days_bound"]], textposition="outside", cliponaxis=False,
                       hovertemplate="Limit %{x}: %{y:.1f}% revenue<extra></extra>"))
fig.update_yaxes(ticksuffix="%")
fig.update_xaxes(title_text="Loss limit")
limit_chart = style(fig, 300)

now = datetime.now(timezone.utc)
updated = now.strftime("%d %b %Y %H:%M UTC")
built = now.strftime("%Y-%m-%dT%H:%M:%SZ")
per_model = lambda page, tab: {m: pages[m][page][tab] for m in MODELS}

live_tabs = {
    "Plan": per_model(0, "Plan"),
    "P&L": per_model(0, "P&L"),
    "Stress tests": per_model(0, "Stress tests"),
    "Method": f"""
{card("How it works", f'''
<p>A simulated battery, no physical asset. Each day it is planned on one of my
<a href="https://codeberg.org/jacobazu/dk1-price-forecasting">DK1 price forecasts</a>, made before the noon auction, and
scored at the real day-ahead prices. Pick the forecast at the top; the ensemble is the default.</p>
<p>The plan is a mixed-integer program: 2 MWh / 1 MW, 90% round trip, one cycle a day. It includes the Nord Pool fee and
{WEAR:.0f} €/MWh wear, so it only trades when the spread pays for them. No grid tariffs or taxes.</p>
<p>Risk: past days' forecast errors, scaled by an EWMA of their volatility, run through the plan. The P&L counts from
{LAUNCH:%d %b %Y}.</p>''')}""",
}

# day-ahead or reserves? the backtest from reserves.py
rv = pd.read_csv("results/reserves_daily.csv", parse_dates=["date"])
RV_OPTS = ["day-ahead", "FCR", "aFRR up", "mFRR up"]
rv_cols = {"rule": ("The rule", INK), "FCR": ("FCR only", TEAL), "mFRR up": ("mFRR up only", GREY),
           "aFRR up": ("aFRR up only", BEIGE), "day-ahead": ("Day-ahead only", ACCENT)}
fig = go.Figure()
for c, (name, colour) in rv_cols.items():
    fig.add_trace(go.Scatter(x=rv["date"], y=rv[c].cumsum(), mode="lines", name=name,
                             line=dict(color=colour, width=3 if c == "rule" else 1.8),
                             hovertemplate=f"{name}: %{{y:,.0f}} €<extra></extra>"))
fig.update_yaxes(tickformat=",.0f", ticksuffix=" €")
rv_chart = style(fig, 380)
rv_m, rv_t = nw_t(rv["rule"] - rv["day-ahead"])
rv_month = rv.groupby(rv["date"].dt.to_period("M"))[RV_OPTS + ["rule"]].mean()
rv_rows = "".join(f"<tr><td>{p.strftime('%b %Y')}</td>" + "".join(
    f"<td class='n'{' style=\'font-weight:600\'' if c == 'rule' else ''}>{r[c]:,.0f}</td>" for c in RV_OPTS + ["rule"])
    + "</tr>" for p, r in rv_month.iterrows())
picks = rv["pick"].value_counts()
rv_span = f"{rv['date'].min():%d %b %Y} to {rv['date'].max():%d %b %Y}"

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
    "Risk": per_model(1, "Risk"),
    "Costs": f"""
<div class='kpis'>
{kpi("Before costs", eur(gross_total['net']), f"{gross_total['sold_per_day']:.2f} MWh sold a day", GREY)}
{kpi("Costs", eur(main_in['cost']), f"{main_in['cost'] / main_in['revenue']:.0%} of the revenue", RED)}
{kpi("After costs", eur(main_in['net']), f"{eur(main_in['net_per_day'])} a day", GREEN)}
{kpi("Days it doesn't trade", str(main_in['days_no_trade']), f"loss days down from {main_after['loss_days']} to {main_in['loss_days']}", TEAL)}
</div>
{card(f"Fees and wear, {bt_span}, ensemble plan",
      "<table><tr><th>Costs</th><th>Plan</th><th class='n'>Costs</th><th class='n'>After costs</th>"
      "<th class='n'>MWh sold a day</th><th class='n'>Days no trade</th><th class='n'>Loss days</th>"
      f"<th class='n'>In the plan vs after (per day)</th></tr>{cost_rows}</table>"
      "<p class='note'>After the fact: costs taken off afterwards. In the plan: it only trades when the spread pays "
      "for them. Wear is an assumption, sources in the README. p: Newey-West.</p>")}""",
    "Day-ahead or reserves?": f"""
<div class='kpis'>
{kpi("The rule", eur(rv['rule'].mean()), "a day, the market that paid most yesterday", GREEN)}
{kpi("Day-ahead only", eur(rv['day-ahead'].mean()), "a day, after fees and wear", ACCENT)}
{kpi("FCR only", eur(rv['FCR'].mean()), "a day", TEAL)}
{kpi("Perfect foresight", eur(rv['best'].mean()), "a day, in hindsight", GREY)}
</div>
{card(f"Where should a DK1 battery earn? Cumulative, {rv_span}, 1 MW", rv_chart +
      f"<p class='note'>The rule beats day-ahead only by {eur(rv_m)} a day (t = {rv_t:.1f}).</p>")}
<div class='grid2 even'>
{card("Per day, by month (€)", "<table><tr><th>Month</th><th class='n'>Day-ahead</th><th class='n'>FCR</th>"
      f"<th class='n'>aFRR up</th><th class='n'>mFRR up</th><th class='n'>The rule</th></tr>{rv_rows}</table>")}
{card("How it works, and why it is too good", f'''
<p>Each day the battery does one thing: day-ahead trading, or 1 MW in FCR, aFRR up or mFRR up. Rule, fixed in
advance: <b>tomorrow goes to the market that paid most today</b>.</p>
<p><b>Weak spots</b></p>
<ul>
<li>Price taker: the DK1 FCR market is only about 7 MW, so a real bid would move the price.</li>
<li>aFRR prices have fallen a lot as batteries joined.</li>
<li>No activation energy, wear on reserves or state of charge.</li>
</ul>''')}
</div>""",
    "Helping Energinet": f"""
<div class='kpis'>
{kpi("Split day", eur(op['split day'].mean()), "a day, capacity chosen at 07:15, day-ahead at 10:30", GREEN)}
{kpi("Whole day, one market", eur(op['whole day'].mean()), "a day, the rule in the tab before", INK)}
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
<p>The split day beats one market a day by {eur(op_m)} a day (Newey-West t = {op_t:.1f}). Same weak spots as the tab
before: price taker, and no activation energy or its wear.</p>''')}
</div>""",
    "Loss limit": f"""
<div class='grid2'>
{card("Revenue given up for each loss limit", limit_chart)}
{card(f"Loss limit backtest, {bt_span}, ensemble plan",
      "<table><tr><th>Limit</th><th class='n'>Days it binds</th><th class='n'>Revenue</th><th class='n'>p</th>"
      f"<th class='n'>Loss days</th><th class='n'>Worst day</th></tr>{lim_rows}</table>"
      "<p class='note'>The limit is on the average of the worst 5% of scenarios. Before fees and wear.</p>")}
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
  .ticket .order {{ padding: 10px 0; border-bottom: 1px solid {LINE}; }}
  .ticket .sub {{ color: {GREY}; font-size: 13px; }}
  .rbar {{ position: relative; height: 24px; margin-top: 2px; }}
  .rbar .rr {{ position: absolute; top: 8px; height: 10px; border-radius: 5px; }}
  .rbar .rm {{ position: absolute; top: 6px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%;
              border: 2px solid #ffffff; }}
  .rbar .rbad {{ position: absolute; top: 8px; height: 10px; width: 3%; border-radius: 5px; background: {RED}; }}
  .rbar .rl {{ position: absolute; top: 4px; font-size: 12px; color: {GREY}; white-space: nowrap; }}
  .rbar .rz {{ position: absolute; top: 2px; bottom: 2px; border-left: 1px dashed {BEIGE}; }}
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


# solar panel with the battery as its buffer, solar/RULES.md, results from solar/solar.py
def solar_tab():
    sm = pd.read_csv("solar/results/summary.csv").iloc[0]
    dl = pd.read_csv("solar/results/daily.csv", parse_dates=["date"])
    names = {"A": "A: no battery, errors at the imbalance price", "B": "B: battery as buffer, day-ahead only",
             "C": "C: B plus Energinet's reserves"}
    cols = {"A": GREY, "B": ACCENT, "C": GREEN}
    month = dl.groupby(dl["date"].dt.to_period("M"))[["A €", "B €", "C €"]].mean()
    fig = go.Figure()
    for k in "ABC":
        fig.add_bar(x=month.index.strftime("%b %Y"), y=month[f"{k} €"], name=names[k], marker_color=cols[k],
                    hovertemplate="%{x}: %{y:,.0f} € a day<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title="€ a day")
    hit = go.Figure()
    for k in "ABC":
        hit.add_bar(y=[names[k]], x=[100 * sm[f"{k} sun hours past the battery"]], orientation="h", marker_color=cols[k],
                    showlegend=False, hovertemplate="%{x:.1f}% of sun hours<extra></extra>")
    hit.add_vline(x=5, line=dict(color=RED, dash="dot"), annotation_text="aim 1 in 20", annotation_position="top")
    hit.update_xaxes(ticksuffix="%", range=[0, 100])
    hit.update_yaxes(autorange="reversed")
    wins = "C wins" if sm["C wins"] else "C doesn't win"
    return f"""
<div class='kpis'>
{kpi("A: no battery", eur(sm['A € a day']), f"a day, imbalance {eur(sm['A imbalance € a day'])} a day", GREY)}
{kpi("B: buffer, day-ahead only", eur(sm['B € a day']), f"a day, {eur(sm['B minus A'])} more than A (t = {sm['B newey-west t']:.1f})", ACCENT)}
{kpi("C: buffer and reserves", eur(sm['C € a day']), f"a day, {eur(sm['C minus A'])} more than A (t = {sm['newey-west t']:.1f})", GREEN)}
{kpi("Main test", wins, "C against A, Newey-West t > 2", INK)}
</div>
{card("€ a day, by month", style(fig, 340))}
{card("Sun hours where an error still went past the battery", style(hit, 200) +
      "<p class='note'>A has no battery, so every error is settled. The aim is at most 1 in 20. "
      "Missed by B and C: errors bigger than the buffer, and a battery fuller or emptier than planned after covering "
      "one, so a later trade can't be made in full.</p>")}
<p class='note'>Backtest, {sm['first']} to {sm['last']}, {int(sm['days'])} days. A 1 MWp panel that produces like DK1's
average solar, the 1 MW / 2 MWh battery and a shared 1 MW grid connection. The battery keeps room and charge for the
1 in 20 worst solar error each hour, measured on earlier days, and covers the error as it happens; the rest is settled
at Energinet's imbalance price. Rules:
<a href="https://codeberg.org/jacobazu/dk1-battery-trade/src/branch/main/solar/RULES.md">solar/RULES.md</a>. Left out: cloud
swings inside the hour, a single park's own weather, intraday trading, activation energy, imbalance fees.</p>"""


if Path("solar/results/summary.csv").exists():
    backtest_tabs["Solar and battery"] = solar_tab()


# bid curves against fixed volumes, bids/RULES.md, results from bids/backtest.py
def bids_tab():
    from bids.curves import LEVELS
    sm = pd.read_csv("bids/results/summary.csv").set_index(["scoring", "arm"])
    q, h = sm.loc["quarter"], sm.loc["hour"]
    main = pd.read_csv("bids/results/tests.csv").set_index(["scoring", "test"]).loc[("quarter", "C - A")]
    win = str(main["curves_win"]).strip().lower() == "true"
    cv = pd.read_csv("bids/results/curves.csv")
    vol = cv.filter(regex=r"^v\d+$")
    sloped = int((vol.max(axis=1) - vol.min(axis=1) > 1e-3).sum())
    timeouts = int((cv.groupby("date")["status"].first() == -1).sum())
    dl = pd.read_csv("bids/results/daily.csv", parse_dates=["date"])
    d = dl[dl["scoring"] == "quarter"].pivot(index="date", columns="arm", values="net").round(2)
    first, last = d.index.min(), d.index.max()

    names = {"A": "A: today's plan, fixed volumes", "B": "B: fixed, planned on the scenario average",
             "C": "C: curves", "D": "D: perfect foresight"}
    gain = {a: q.loc[a, "per_day"] - q.loc["A", "per_day"] for a in "CBD"}
    bars = go.Figure(go.Bar(y=[names[a] for a in gain], x=list(gain.values()), orientation="h",
                            marker_color=[ACCENT if a == "C" else BEIGE for a in gain],
                            text=[f"{v:+.2f} €" for v in gain.values()], textposition="outside", cliponaxis=False,
                            hovertemplate="%{x:+.2f} € a day<extra></extra>"))
    bars.update_yaxes(autorange="reversed")
    bars.update_xaxes(ticksuffix=" €", range=[1.2 * min(0, *gain.values()), 1.2 * max(0, *gain.values())])  # room for labels
    cum = (d["C"] - d["A"]).cumsum()
    line = go.Figure(go.Scatter(x=cum.index, y=cum, mode="lines", line=dict(color=ACCENT, width=2),
                                showlegend=False, hovertemplate="%{y:+,.0f} €<extra></extra>"))
    line.add_hline(y=0, line=dict(color=BEIGE, width=1))
    line.update_yaxes(ticksuffix=" €")

    cols = [("per_day", "€ a day", "{:,.2f}"), ("worst_day", "Worst day", "{:,.0f}"),
            ("worst_5pct", "Worst 5% of days, mean", "{:,.0f}"), ("max_drawdown", "Max drawdown", "{:,.0f}"),
            ("sharpe", "Sharpe", "{:.1f}"), ("loss_days", "Loss days", "{:,.0f}"),
            ("days_off", "Imbalance days", "{:,.0f}")]
    late = (f"<p>On {timeouts} day{'s' if timeouts > 1 else ''} the program ran out of time and today's plan was "
            "used.</p>" if timeouts else "")
    head = "<tr><th>Bid</th>" + "".join(f"<th class='n'>{t}</th>" for _, t, _ in cols) + "</tr>"
    body = "".join(f"<tr{' class=sel' if a == 'C' else ''}><td>{names[a]}</td>"
                   + "".join(f"<td class='n'>{f.format(q.loc[a, c])}</td>" for c, _, f in cols) + "</tr>"
                   for a in "ABCD")
    rules = "https://codeberg.org/jacobazu/dk1-battery-trade/src/branch/main/bids/RULES.md"
    return f"""
<div class='kpis'>
{kpi("Main test", "Curves win" if win else "Curves don't win",
     f"{main['per_day']:+.2f} € a day against today's plan, Holm p {main['p_holm']:.2f}", INK)}
{kpi("Hours with a sloped curve", f"{sloped:,} of {len(cv):,}",
     "all curves flat, the same as fixed volumes" if sloped == 0 else f"{len(cv) - sloped:,} flat", ACCENT)}
{kpi("Curves", f"{q.loc['C', 'per_day']:,.2f} €", f"a day, against {q.loc['A', 'per_day']:,.2f} € for today's plan", TEAL)}
{kpi("Perfect foresight", f"{q.loc['D', 'per_day']:,.2f} €",
     f"a day, the curves get {main['gap_closed']:.0%} of the way there from today's plan", GREY)}
</div>
<div class='grid2'>
<div>
{card("€ a day more than today's plan, after fees and wear", style(bars, 220, hover="y unified"))}
{card("Curves minus today's plan, running total", style(line, 260))}
</div>
{card("How it works", f'''
<p>Rules: <a href="{rules}">bids/RULES.md</a>.</p>
<p>Today the battery bids fixed volumes. Here it bids a curve for each hour instead: MW to sell or buy at
{len(LEVELS)} prices, from the {100 * LEVELS[0]:.0f}th to the {100 * LEVELS[-1]:.0f}th percentile of the hour's price
scenarios (up to {cv['scenarios'].max()}). One optimisation picks all 24 curves together, so the battery can deliver
what clears in every scenario and is empty at the start and end of the day. A curve never sells less at a higher price,
as Nord Pool requires.</p>
<p>Each quarter-hour clears at its own price on the hour's curve. What the battery can't deliver is settled at the
imbalance price.</p>
<p><b>Why flat.</b> A sloped curve sells more, or buys less, when its hour clears high. Then the charge left at
midnight depends on the prices, but the battery has to be empty in every scenario. The program chose flat curves every
time.</p>
{late}
<p>Left out: block and linked orders, a value for charge left at midnight, intraday.</p>''')}
</div>
{card(f"Per bid, {len(d)} days", f"<table>{head}{body}</table>"
      f"<p class='note'>€, per quarter-hour, after fees and wear. Scored per hour: curves "
      f"{h.loc['C', 'per_day']:.2f}, today's plan {h.loc['A', 'per_day']:.2f} € a day.</p>")}
<p class='note'>Backtest, {first:%d %b %Y} to {last:%d %b %Y}. A {SETUP['power_mw']} MW / {SETUP['cap_mwh']} MWh battery,
its bids don't move the price.</p>"""


if Path("bids/results/summary.csv").exists():
    backtest_tabs["Bid curves"] = bids_tab()


def finding():
    """one line for the bottom of the main page: what the split day earned in the backtest"""
    split, one, da = (op[c].mean() for c in ["split day", "whole day", "day-ahead only"])
    tab = "Helping Energinet"
    return (f"<p>Backtest, {op_span}: split between day-ahead and Energinet's reserves the battery earned "
            f"{eur(split)} a day, in one market a day {eur(one)}, in day-ahead only {eur(da)} "
            f"(<a href='backtest.html#tab-t{list(backtest_tabs).index(tab)}'>{tab}</a>).</p>")


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def level_card(r):
    if not (r / "level_check.csv").exists():
        return ""
    lc = pd.read_csv(r / "level_check.csv")
    f = go.Figure(go.Bar(x=lc["year"].astype(str), y=100 * lc["in_90"], marker_color=INK, showlegend=False,
                         customdata=100 * lc["in_50"],
                         hovertemplate="%{y:.0f}% of months inside 5% to 95%, %{customdata:.0f}% inside 25% to 75%"
                                       "<extra></extra>"))
    f.add_hline(y=90, line=dict(color=ACCENT, width=2, dash="dot"))
    f.update_yaxes(ticksuffix="%", range=[0, 105])
    return card("Month levels, 12 months ahead: months inside the 5% to 95% band",
                style(f, 220, hover="closest")
                + "<p class='note'>Started from the last month, not the forward, with the model fitted on earlier "
                  "months only. Dotted: 90%. Could be improved: there is no free history of DK1 forward prices to "
                  "start from instead.</p>")


def years_strips(r):
    """each 12 months from Dec 2018 to Nov 2026: where the real value fell in the paths"""
    if not (r / "years.csv").exists():
        return ""
    ys = pd.read_csv(r / "years.csv")
    for c in ["in_90", "in_50"]:
        ys[c] = ys[c].astype(str).str.lower() == "true"
    out = ""
    for meas in dict.fromkeys(ys["measure"]):
        part = ys[ys["measure"] == meas]
        f = go.Figure()
        for model in dict.fromkeys(part["model"]):
            q = part[part["model"] == model]
            col = [GREEN if a else ("#9fd3a8" if b else RED) for a, b in zip(q["in_50"], q["in_90"])]
            f.add_trace(go.Scatter(x=q["year"].astype(str), y=[f"{model}  {q['in_90'].sum()}/{len(q)}"] * len(q),
                                   mode="markers", showlegend=False,
                                   marker=dict(symbol="square", size=26, color=col),
                                   customdata=100 * q["below_real"],
                                   hovertemplate="%{customdata:.0f}% of paths below the real value<extra></extra>"))
        f.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
        f.update_xaxes(showgrid=False)
        out += card(meas[0].upper() + meas[1:], style(f, 130, top=10, hover="closest"))
    return (f"<div class='grid2'><div>{out}</div>"
            + card("Eight years", "<p>The same check for each 12 months to November, 2019 to 2026, with b, the drift "
                   "and the spread factor from earlier months only. 100 paths a year.</p>"
                   "<p>Dark green: the real value in the paths' middle half. Light green: between 5% and 95%. "
                   "Red: outside. Right paths give about 7 of 8 inside and 4 of 8 in the middle half.</p>")
            + "</div>")


def value_tabs():
    """value.html: what a 1 MW / 2 MWh battery is worth in 2027 from the forward prices of one day (value/)"""
    r = Path("value/results")
    v = pd.read_csv(r / "value.csv").set_index("value")
    fm, pm = pd.read_csv(r / "forward_months.csv"), pd.read_csv(r / "paths_months.csv")
    vm, g = pd.read_csv(r / "value_months.csv"), pd.read_csv(r / "greeks.csv")
    hd, hs = pd.read_csv(r / "hedge.csv").set_index("hedge"), pd.read_csv(r / "hedge_sizes.csv")
    sp = pd.read_csv(r / "spread_model.csv").iloc[0]
    vp = pd.read_csv(r / "value_paths.csv")
    day = pd.Timestamp(fm["trade_date"].iloc[0])
    tot, intr, dr = v.loc["total"], v.loc["intrinsic"], v.loc["total with drift"]
    share = [i for i in v.index if i.startswith("total at")][0]
    mix = v.loc[[i for i in v.index if i.startswith("with reserves")][0]]
    mk = pd.read_csv(r / "value_markets.csv")
    rp = pd.read_csv(r / "value_reserve_prices.csv")
    rc = pd.read_csv(r / "value_reserve_costs.csv")
    trend_k = 1 + mk["last_year_change"].iloc[1:].to_numpy()
    code = "https://codeberg.org/jacobazu/dk1-battery-trade/src/branch/main/value"

    # forward per month and where the paths' month averages land
    f1 = go.Figure()
    f1.add_trace(go.Bar(x=MONTHS, y=pm["p95"] - pm["p5"], base=pm["p5"], marker_color=LINE, name="Paths, 5% to 95%",
                        customdata=pm["p95"], hovertemplate="%{base:.0f} to %{customdata:.0f} €/MWh<extra></extra>"))
    f1.add_trace(go.Scatter(x=MONTHS, y=fm["price"], mode="lines+markers", line=dict(color=ACCENT, width=2),
                            marker=dict(size=8), name="Forward", hovertemplate="%{y:.1f} €/MWh<extra></extra>"))
    f1.update_yaxes(ticksuffix=" €")

    # value per month: on the forward curve, and over the paths
    f2 = go.Figure()
    f2.add_trace(go.Bar(x=MONTHS, y=vm["intrinsic"], marker_color=BEIGE, name="On the forward curve",
                        hovertemplate="%{y:,.0f} €<extra></extra>"))
    f2.add_trace(go.Bar(x=MONTHS, y=vm["total"], marker_color=ACCENT, name="Over the paths, 5% to 95%",
                        error_y=dict(type="data", symmetric=False, array=vm["p95"] - vm["total"],
                                     arrayminus=vm["total"] - vm["p5"], color=GREY, thickness=1, width=3),
                        hovertemplate="%{y:,.0f} €<extra></extra>"))
    f2.add_trace(go.Scatter(x=MONTHS, y=vm["with_reserves"], mode="markers", name="With reserves",
                            marker=dict(color=INK, size=9, symbol="line-ew-open", line=dict(width=3)),
                            hovertemplate="%{y:,.0f} €<extra></extra>"))
    f2.update_layout(bargap=0.3, bargroupgap=0.08)
    f2.update_yaxes(ticksuffix=" €")

    # with reserves: which market the days go to, and what each brings
    f5 = go.Figure(go.Bar(x=mk["market"], y=mk["income"], marker_color=[ACCENT, INK, INK, INK], showlegend=False,
                          customdata=100 * mk["share_of_days"], text=[f"{x:.0%} of days" for x in mk["share_of_days"]],
                          textposition="outside", cliponaxis=False,
                          hovertemplate="%{y:,.0f} € a year, %{customdata:.0f}% of days<extra></extra>"))
    f5.update_yaxes(ticksuffix=" €")

    # value with reserves if reserve prices are k times last year's
    sc, tr = rp[rp["reserve_prices"] != "trend"].copy(), rp[rp["reserve_prices"] == "trend"].iloc[0]
    sc["k"] = 100 * sc["reserve_prices"].astype(float)
    f6 = go.Figure()
    f6.add_trace(go.Scatter(x=sc["k"], y=sc["per_day"], mode="lines+markers", line=dict(color=INK, width=2),
                            marker=dict(size=8), name="With reserves", customdata=100 * sc["reserve_days"],
                            hovertemplate="%{y:,.0f} € a day, %{customdata:.0f}% of days in reserves<extra></extra>"))
    f6.add_hline(y=v.loc[share, "per_day"], line=dict(color=ACCENT, width=2, dash="dot"))
    f6.add_annotation(x=0, y=v.loc[share, "per_day"], xanchor="left", yanchor="bottom", showarrow=False,
                      text="day-ahead only", font=dict(color=ACCENT, size=12))
    f6.add_trace(go.Scatter(x=[100], y=[tr["per_day"]], mode="markers", name="Last year's change once more",
                            marker=dict(color=ACCENT, size=11, symbol="diamond"),
                            hovertemplate="%{y:,.0f} € a day<extra></extra>"))
    f6.update_xaxes(ticksuffix="%")

    # value with reserves if each reserve day delivers some MWh
    f7 = go.Figure(go.Scatter(x=rc["mwh_a_day"], y=rc["per_day"], mode="lines+markers", line=dict(color=INK, width=2),
                              marker=dict(size=8), showlegend=False, customdata=100 * rc["reserve_days"],
                              hovertemplate="%{y:,.0f} € a day, %{customdata:.0f}% of days in reserves<extra></extra>"))
    f7.add_hline(y=v.loc[share, "per_day"], line=dict(color=ACCENT, width=2, dash="dot"))
    f7.add_annotation(x=0, y=v.loc[share, "per_day"], xanchor="left", yanchor="bottom", showarrow=False,
                      text="day-ahead only", font=dict(color=ACCENT, size=12))
    f7.update_xaxes(ticksuffix=" MWh")
    f7.update_yaxes(ticksuffix=" €", rangemode="tozero")
    f6.update_yaxes(ticksuffix=" €", rangemode="tozero")

    value_tab = f"""
<div class='kpis'>
{kpi("Day-ahead, each day's prices known", f"{tot['per_day']:,.0f} € a day", f"{intr['per_day']:,.0f} on the forward curve; 1 year in 20 below {tot['year_p5']:,.0f} € a year", ACCENT)}
{kpi("If spreads keep growing", f"{dr['per_day']:,.0f} € a day", f"1 year in 20 below {dr['year_p5']:,.0f} € a year", GREY)}
{kpi("With reserves", f"{mix['per_day']:,.0f} € a day", f"1 year in 20 below {mix['year_p5']:,.0f} € a year", INK)}
{kpi("Reserve days", f"{1 - mk['share_of_days'].iloc[0]:.0%}", "of the year", GREY)}
</div>
<div class='grid2 even'>
{card(f"Forward price per month, {day:%d %b %Y}", style(f1, 300))}
{card("Value per month, after fees and wear", style(f2, 300))}
</div>
<div class='grid2 even'>
{card("With reserves: income by market over the year", style(f5, 300, hover="closest"))}
{card("If reserve prices are a share of Dec 2025 to Nov 2026", style(f6, 300, hover="closest"))}
</div>
<div class='grid2 even'>
{card("If aFRR and mFRR days deliver energy: MWh a day, with wear and the 10% loss", style(f7, 300, hover="closest"))}
{card("Reserves rest on an assumption", "<p>2027 reserve prices look like Dec 2025 to Nov 2026. Each day the battery "
      "takes the market that paid most the day before. It is paid the clearing price.</p>"
      f"<p>FCR days deliver what the grid frequency asked for (netztransparenz.de, Dec 2025 to Nov 2026), with wear "
      f"and the loss bought back: {mk['energy_cost_a_day'].iloc[1]:,.0f} € a day. For aFRR and mFRR the energy is "
      "not in the public data, so it is shown on a scale; what it is paid is left out.</p>"
      "<p>Over the last year aFRR up fell "
      f"{1 - trend_k[1]:.0%}, FCR changed {trend_k[0] - 1:+.0%} and mFRR up {trend_k[2] - 1:+.0%}.</p>"
      f"<p>Day-ahead days count at {share.split()[2]} of perfect foresight, what the battery's own plan reaches "
      "in the backtest.</p>")}
</div>"""

    # hedge: income over the year with and without the forwards sold
    F, hrs = fm["price"].to_numpy(), fm["hours"].to_numpy()
    y = vp["year"].to_numpy()
    pay = (F - vp[[f"price_{m}" for m in range(1, 13)]].to_numpy()) * hrs
    mq = {"Jan 2027": [1], "Feb 2027": [2], "Mar 2027": [3], "Q2 2027": [4, 5, 6], "Q3 2027": [7, 8, 9],
          "Q4 2027": [10, 11, 12]}
    sold = hs[hs["hedge"] == "months and quarters"].set_index("contract")["mw_sold"]
    hedged = y + sum(sold[c] * pay[:, [m - 1 for m in ms]].sum(axis=1) for c, ms in mq.items())
    bins = dict(start=min(y.min(), hedged.min()) // 10000 * 10000, size=10000)
    f3 = go.Figure()
    f3.add_trace(go.Histogram(x=y, xbins=bins, marker_color=BEIGE, name="No hedge",
                              hovertemplate="%{y} paths<extra></extra>"))
    f3.add_trace(go.Histogram(x=hedged, xbins=bins, marker_color=ACCENT, opacity=0.75, name="Forwards sold",
                              hovertemplate="%{y} paths<extra></extra>"))
    f3.update_layout(barmode="overlay")
    f3.update_xaxes(ticksuffix=" €")

    f4 = go.Figure(go.Bar(x=sold.index, y=sold.to_numpy(), marker_color=ACCENT, showlegend=False,
                          text=[f"{x:.3f}" for x in sold], textposition="outside", cliponaxis=False,
                          hovertemplate="%{y:.3f} MW<extra></extra>"))
    f4.update_yaxes(ticksuffix=" MW")

    no, mqh, yo = hd.loc["none"], hd.loc["months and quarters"], hd.loc["year only"]
    nr, mr = hd.loc["none, with reserves"], hd.loc["months and quarters, with reserves"]
    year_mw = hs[hs["hedge"] == "year only"]["mw_sold"].iloc[0]
    hedge_tab = f"""
<div class='kpis'>
{kpi("Income variance removed", f"{mqh['variance_cut']:.0%}", f"months and quarters sold; year only {yo['variance_cut']:.0%}", ACCENT)}
{kpi("Bad year, no hedge", f"{no['bad_case']:,.0f} €", "below the mean, 1 year in 20", GREY)}
{kpi("Bad year, hedged", f"{mqh['bad_case']:,.0f} €", "below the mean, 1 year in 20", INK)}
{kpi("All 2027 forwards up 1 €/MWh", f"{g['delta_mwh'].sum():+,.0f} €", "change in value", GREY)}
</div>
<div class='grid2'>
{card(f"Income in 2027, {len(y)} paths", style(f3, 320))}
{card("MW sold of each forward", style(f4, 320, hover="closest")
      + f"<p class='note'>Or the year contract only: {year_mw:.3f} MW.</p>")}
</div>
<p class='note'>With reserves the forwards remove {mr['variance_cut']:.0%} of the variance: a bad year
{nr['bad_case']:,.0f} € below the mean unhedged, {mr['bad_case']:,.0f} € hedged.</p>"""

    # check: both attempts against the last 12 months
    ck = pd.concat([pd.read_csv(r / f).assign(attempt=name)
                    for name, f in [("First attempt", "check.csv"), ("Second attempt", "check2.csv")]])
    strips = ""
    for meas in dict.fromkeys(ck["measure"]):
        part = ck[ck["measure"] == meas]
        pct = "below zero" in meas
        k = 100 if pct else 1
        fmt = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:,.0f}")
        f = go.Figure()
        for _, row in part.iterrows():
            col = GREEN if str(row["passed"]).lower() == "true" else RED
            f.add_trace(go.Scatter(x=[k * row["p5"], k * row["p95"]], y=[row["attempt"]] * 2, mode="lines",
                                   line=dict(color=col, width=10), showlegend=False,
                                   hovertemplate=f"paths 5% to 95%: {fmt(row['p5'])} to {fmt(row['p95'])}<extra></extra>"))
            f.add_trace(go.Scatter(x=[k * row["p50"]], y=[row["attempt"]], mode="markers", showlegend=False,
                                   marker=dict(color="#ffffff", size=9, line=dict(color=col, width=2)),
                                   hovertemplate=f"paths, median {fmt(row['p50'])}<extra></extra>"))
        real = part["real"].iloc[0]
        f.add_vline(x=k * real, line=dict(color=INK, width=2))
        f.add_annotation(x=k * real, y=1.0, yref="paper", yanchor="bottom", text=f"real {fmt(real)}",
                         showarrow=False, font=dict(color=INK, size=12))
        lo, hi = k * min(part["p5"].min(), real), k * max(part["p95"].max(), real)
        f.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
        f.update_xaxes(ticksuffix="%" if pct else "", range=[lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)])
        strips += card(meas[0].upper() + meas[1:], style(f, 140, top=24, hover="closest"))
    about = (f"<p>The gaps between hours grow {sp['b']:.2f} as fast as the price level, the same in every year, and "
             f"each year's gaps are a further {sp['spread_factor_sd']:.0%} up or down (one standard deviation). "
             f"Measured on DK1 prices {(pd.Period(sp['from'], 'M') - 24).strftime('%b %Y')} to {pd.Period(sp['to'], 'M').strftime('%b %Y')}, "
             "each month against the same month two years before. "
             "In the 2021-22 gas crisis the gaps grew fully with the level.</p>"
             "<p>First attempt: gaps grow fully with the level. The value and the hedge use the second.</p>"
             f"<p>With drift: at the same level the gaps also grew {np.exp(sp['two_year_drift']) - 1:.0%} every two "
             "years. Shown on the Value tab as a second number.</p>"
             f"<p>Code: <a href='{code}'>value/</a>.</p>")
    check_tab = f"""
<div class='grid2'>
<div>{strips}
<p class='note'>Dec 2025 to Nov 2026 at its real monthly prices, weeks drawn from the two years before, 200 paths.
Bar: the paths' 5% to 95%, green if the real value is inside it, red if not. Dot: the paths' median.</p></div>
{card("The assumption", about)}
</div>{years_strips(r)}<div class='grid2'>{level_card(r)}</div>"""
    return {"Value": value_tab, "Hedge": hedge_tab, "Check": check_tab}


live_tabs = {k: v for k, v in [*[(k, v) for k, v in live_tabs.items() if k != "Method"],
                                ("Helping Energinet", live_split()), ("Method", live_tabs["Method"])]}

Path("docs").mkdir(exist_ok=True)
Path("docs/index.html").write_text(
    render("DK1 battery trading", live_tabs, "<a href='backtest.html'>Backtest</a><a href='value.html'>2027 value</a>",
           finding()), encoding="utf-8")
Path("docs/backtest.html").write_text(
    render("DK1 battery trading: backtest", backtest_tabs,
           "<a href='index.html'>Live page</a><a href='value.html'>2027 value</a>",
           f"<p>Backtest, {bt_span}. Each day was planned on a forecast made without that day's prices, but the "
           f"forecasts were made afterwards. The live P&L is on the <a href='index.html'>main page</a>.</p>"),
    encoding="utf-8")
print(f"docs/index.html: {len(ens['lv'])} live days, P&L {eur(ens['pnl'].iloc[-1]) if len(ens['lv']) else '-'} "
      f"(ensemble), next plan {latest:%d %b %Y}")
print(f"docs/backtest.html: {ens['n']} backtest days")
if "energy_cost_a_day" in pd.read_csv("value/results/value_markets.csv").columns:
    Path("docs/value.html").write_text(
        render("DK1 battery: what is it worth in 2027?", value_tabs(),
               "<a href='index.html'>Live page</a><a href='backtest.html'>Backtest</a>",
               "<p>Valued from the DK1 forward prices of one day. A 1 MW / 2 MWh battery, one cycle a day, "
               "day-ahead, or reserves on the days they paid more, after Nord Pool's fee and wear.</p>"),
        encoding="utf-8")
    print("docs/value.html")

# summary for the desk page (jacobq.dk/desk), which pulls every project into one book
d_all = runs["ensemble"]
d_done = d_all.dropna(subset=["realized"])
d_live, d_next = d_done[d_done["live"]], d_all.iloc[-1]
k_bad, n_bad = int((d_done["realized"] < d_done["floor"]).sum()), len(d_done)
rate = k_bad / n_bad
planned = d_next["date"] == latest and pd.isna(d_next["realized"])
if planned:
    qn = np.where(np.abs(d_next["q"]) < 1e-6, 0, d_next["q"])
    position = f"Buy {hours(windows(qn < 0))}, sell {hours(windows(qn > 0))}" if (qn != 0).any() else "No trade"
share_live = d_live["realized"].sum() / d_live["perfect"].sum()
desk = {
    "name": "Battery, day-ahead", "url": "https://jacobq.dk/dk1-battery-trade/",
    "updated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
    "status": {"ok": bool(planned), "text": f"Plan for {latest:%a %d %b} saved" if planned else f"No plan for {latest:%a %d %b}"},
    "tomorrow": {"date": f"{latest:%Y-%m-%d}", "position": position, "expected": round(float(d_next["expected"])),
                 "bad": round(float(d_next["floor"]))} if planned else None,
    "pnl": {"dates": d_live["date"].dt.strftime("%Y-%m-%d").tolist(), "daily": d_live["realized"].round(2).tolist(),
            "expected": d_live["expected"].round(2).tolist(), "floor": d_live["floor"].round(2).tolist()},
    # tomorrow hour by hour: MWh (+ sell, - buy) and the forecast price
    "plan": {"q": np.round(qn, 2).tolist(), "price": np.round(d_next["f"], 1).tolist()} if planned else None,
    # x on a scale from lo to hi, aim marks the promise; the desk page draws each as a bar
    "checks": [{"name": "Bad days, aim 5%", "value": f"{rate:.1%}", "x": round(100 * rate, 2), "aim": 5, "lo": 0, "hi": 15,
                "light": "green" if rate <= 0.065 else "amber" if rate <= 0.09 else "red"},
               {"name": "Of perfect foresight", "value": f"{share_live:.0%}", "x": round(100 * share_live, 1), "aim": 94, "lo": 50, "hi": 100,
                "light": "green" if share_live >= 0.85 else "amber"}],
}
Path("docs/desk.json").write_text(json.dumps(desk, ensure_ascii=False), encoding="utf-8")
