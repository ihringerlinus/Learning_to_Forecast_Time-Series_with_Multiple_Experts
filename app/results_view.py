"""Ergebnis-Ansicht Strom und Wind (Tab «Strom & Wind» der App).

Zeigt die fertigen Forschungsergebnisse aus 07_electricity und 09_wind, live wird hier nichts gerechnet.
Grundlage sind die Walk-Forward-Prognosen im Eval-Zeitraum (Nov. 2025 bis Feb. 2026):
results/forecasts/07_res.parquet, 07_wts.parquet, 09_res.parquet, 09_wts.parquet und für den Vergleich
mit der Volatilität 06_res.parquet. Die Dateien sind gitignored und liegen nur lokal.

Kennzahlen wie in 08_correlation_vs_win: Strom MAPE, Wind skalierter MAE (|y−ŷ| / mittleres Niveau je
Land und Horizont), Volatilität QLIKE. Tests: Diebold-Mariano mit Newey-West-Varianz (wie dm_p in 08).
"""
from pathlib import Path
from statistics import NormalDist

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize
from scipy.stats import spearmanr

FC_DIR = Path(__file__).resolve().parent.parent / "src" / "results" / "forecasts"

INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, TEAL, PURPLE = "#2a78d6", "#c2601d", "#1d8a72", "#7b4fb3"
AXIS = dict(labelColor=MUTED, titleColor=INK_2, gridColor=GRID, domainColor="#c3c2b7", tickColor="#c3c2b7")

FMS = ["Chronos-2-full", "TimesFM-2.5", "TiRex", "FlowState"]
CLASSIC = ["SNaive", "SeasReg"]
COMBOS = ["Statisch", "Gate linear", "Gate linear [nur disagree]", "Gate MLP", "Gleichgewicht", "Auswahl"]
POOLS = {"4 FMs": "4 Foundation Models", "2 FMs (alt)": "2 FMs (Chronos, TimesFM)",
         "4 FMs + klassisch": "4 FMs + SNaive/SeasReg"}

DOMAINS = {
    "Strom": dict(file="07_res.parquet", wts="07_wts.parquet", loss="ape", metric="MAPE",
                  unit="Stromlast (MW)", notebook="07_electricity",
                  countries={"de": "Deutschland", "fr": "Frankreich", "it": "Italien", "es": "Spanien"}),
    "Wind": dict(file="09_res.parquet", wts="09_wts.parquet", loss="smae", metric="sMAE",
                 unit="Wind onshore (MW)", notebook="09_wind",
                 countries={"de": "Deutschland", "fr": "Frankreich", "es": "Spanien", "pl": "Polen"}),
}
VOLA = dict(file="06_res.parquet", loss="qlike")      # nur für den Vergleich Korrelation vs. Gewinn

LABELS = {"Chronos-2-full": "Chronos-2", "TimesFM-2.5": "TimesFM-2.5", "TiRex": "TiRex", "FlowState": "FlowState",
          "SNaive": "Saisonal naiv", "SeasReg": "Saisonale Regression",
          "Statisch": "Statisch (feste Gewichte)", "Gate linear": "Gate linear",
          "Gate linear [nur disagree]": "Gate linear (nur Uneinigkeit)", "Gate MLP": "Gate MLP",
          "Gleichgewicht": "Gleichgewicht", "Auswahl": "Auswahl (bestes im Training)"}
ROLE = {**{m: "Experte" for m in FMS + CLASSIC}, "Statisch": "Statisch", "Gate linear": "Gate",
        "Gate linear [nur disagree]": "Gate", "Gate MLP": "Gate", "Gleichgewicht": "Einfach", "Auswahl": "Einfach"}


def hlabel(h):
    return "1 Stunde" if h == 1 else f"{h} Stunden"


# =====================================================================================
# Daten und Kennzahlen
# =====================================================================================
def loss(kind, y, f, level=None):
    """Fehler pro Prognose wie in 08 (Strom/Wind in %, damit die Tabellen lesbar sind)."""
    if kind == "qlike":
        r = y / f
        return r - np.log(r) - 1
    if kind == "smae":
        return 100 * np.abs(y - f) / level
    return 100 * np.abs(y - f) / y


def dm_p(d, h):
    """Diebold-Mariano, zweiseitig, Newey-West mit max(h−1, 24) Lags (wie 08)."""
    d = d[np.isfinite(d)]
    T, u, L = len(d), d - d.mean(), max(h - 1, 24)
    var = u @ u / T + 2 * sum((1 - l / (L + 1)) * (u[l:] @ u[:-l]) / T for l in range(1, L + 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * (1 - NormalDist().cdf(abs(d.mean() / np.sqrt(var / T))))


def missing_files():
    need = [d["file"] for d in DOMAINS.values()] + [d["wts"] for d in DOMAINS.values()]
    return [f for f in need if not (FC_DIR / f).exists()]


@st.cache_data(show_spinner="Ergebnisse werden geladen …")
def load_res(fname, kind):
    r = pd.read_parquet(FC_DIR / fname)
    r["target_date"] = pd.to_datetime(r["target_date"])
    level = r.groupby(["sid", "h"])["y"].transform("mean").to_numpy()       # nur für sMAE (Wind)
    r["l"] = loss(kind, r["y"].to_numpy(), r["mean"].to_numpy(), level)
    return r


@st.cache_data(show_spinner=False)
def load_weights(domain):
    """Gewichte der Kombinationen mit Land und Zielstunde. 0X_wts hat dieselbe Zeilenfolge wie die
    Kombinations-Zeilen in 0X_res (so in 07/09 gespeichert)."""
    cfg = DOMAINS[domain]
    r = load_res(cfg["file"], cfg["loss"])
    w = pd.read_parquet(FC_DIR / cfg["wts"])
    rc = r[r["model"].isin(w["model"].unique())].reset_index(drop=True)
    if len(rc) != len(w) or not (rc[["pool", "h", "model"]].to_numpy() == w[["pool", "h", "model"]].to_numpy()).all():
        return None
    return w.assign(sid=rc["sid"].to_numpy(), target_date=rc["target_date"].to_numpy())


def loss_table(r, pool, h, sid):
    """Mittlerer Fehler je Modell + DM-Tests gegen «Auswahl» und das ex post beste FM."""
    g = r[(r["pool"] == pool) & (r["h"] == h)]
    if sid != "alle":
        g = g[g["sid"] == sid]
    L = g.pivot_table(index=["sid", "target_date"], columns="model", values="l")
    mean = L.mean()
    fms = [m for m in FMS if m in L]
    best = mean[fms].idxmin()
    rows = []
    for m in L.columns:
        rows.append({"model": m, "Fehler": mean[m],
                     "vs_auswahl": 100 * (mean[m] / mean["Auswahl"] - 1),
                     "p_auswahl": dm_p((L[m] - L["Auswahl"]).to_numpy(), h) if m != "Auswahl" else np.nan,
                     "vs_best": 100 * (mean[m] / mean[best] - 1),
                     "p_best": dm_p((L[m] - L[best]).to_numpy(), h) if m != best else np.nan})
    return pd.DataFrame(rows).set_index("model"), best


@st.cache_data(show_spinner="Korrelationen werden berechnet …")
def correlation_points():
    """Pro Serie × Horizont (Pool 4 FMs): mittlere Fehlerkorrelation der FMs, ex-post-Obergrenze fester
    Gewichte, erreichter Gewinn «Statisch» out-of-sample und Fehlerzerlegung, wie in 08."""
    sets = {"Strom": (DOMAINS["Strom"]["file"], "ape"), "Wind": (DOMAINS["Wind"]["file"], "smae"),
            "Volatilität": (VOLA["file"], "qlike")}
    rows = []
    for domain, (fname, kind) in sets.items():
        if not (FC_DIR / fname).exists():
            continue
        r = load_res(fname, kind)
        r = r[r["pool"] == "4 FMs"]
        for (sid, h), g in r.groupby(["sid", "h"]):
            M = g.pivot_table(index="target_date", columns="model", values="mean")
            M = M[[m for m in FMS if m in M]].dropna()
            y = g.groupby("target_date")["y"].first().reindex(M.index).to_numpy()
            F = M.to_numpy()
            E = np.log(y[:, None] / F)
            Cm = np.corrcoef(E.T)
            level = y.mean()
            lf = lambda f: loss(kind, y[:, None] if f.ndim == 2 else y, f, level).mean(0)
            best = lf(F).min()
            obj = lambda z: lf(F @ (np.exp(z) / np.exp(z).sum()))
            z = minimize(obj, np.zeros(F.shape[1]), method="Nelder-Mead", options={"maxiter": 4000}).x
            Lm = g.groupby("model")["l"].mean()
            spec = np.log(F) - np.log(F).mean(1, keepdims=True)
            common = np.log(y) - np.log(F).mean(1)
            rows.append({"Domäne": domain, "Serie": sid, "h": h,
                         "Korrelation": Cm[np.triu_indices_from(Cm, 1)].mean(),
                         "Obergrenze %": -100 * (obj(z) / best - 1),
                         "Statisch %": -100 * (Lm["Statisch"] / Lm[[m for m in FMS if m in Lm]].min() - 1),
                         "gemeinsamer Fehler %": 100 * common.std(),
                         "modellspezifisch %": 100 * spec.var() / (spec.var() + common.var())})
    return pd.DataFrame(rows)


# =====================================================================================
# Grafiken
# =====================================================================================
ROLE_COLORS = alt.Scale(domain=["Statisch", "Gate", "Einfach", "Experte"], range=[BLUE, TEAL, PURPLE, MUTED])


def error_chart(tab, metric, order):
    c = tab.reindex(order).dropna(subset=["Fehler"]).reset_index()
    c["Modell"] = c["model"].map(LABELS)
    c["Rolle"] = c["model"].map(ROLE)
    c["Δ Auswahl"] = c["vs_auswahl"].map(lambda x: f"{x:+.1f} %")
    sort = c["Modell"].tolist()
    y = alt.Y("Modell:N", sort=sort, title=None,
              axis=alt.Axis(labelColor=INK_2, labelFontSize=12, domain=False, ticks=False, labelLimit=320))
    tip = [alt.Tooltip("Modell:N"), alt.Tooltip("Fehler:Q", title=metric, format=".3f"),
           alt.Tooltip("Δ Auswahl:N", title="vs. Auswahl")]
    bars = alt.Chart(c).mark_bar(height=16, cornerRadiusEnd=2).encode(
        y=y, x=alt.X("Fehler:Q", title=metric + (" (%)" if metric != "QLIKE" else ""), axis=alt.Axis(**AXIS)),
        color=alt.Color("Rolle:N", scale=ROLE_COLORS, legend=None), tooltip=tip)
    text = alt.Chart(c).mark_text(align="left", dx=4, color=INK_2, fontSize=11).encode(
        y=y, x="Fehler:Q", text=alt.Text("Fehler:Q", format=".2f"))
    return (bars + text).properties(height=30 * len(c)).configure_view(strokeWidth=0)


def weights_chart(w, pool_models):
    c = w.melt(id_vars=["Land"], value_vars=pool_models, var_name="model", value_name="Gewicht")
    c["Modell"] = c["model"].map(LABELS)
    colors = alt.Scale(domain=[LABELS[m] for m in FMS + CLASSIC],
                       range=[BLUE, ORANGE, TEAL, PURPLE, "#b5b3a8", "#d8d6cc"])
    return alt.Chart(c).mark_bar().encode(
        y=alt.Y("Land:N", title=None, sort=w["Land"].tolist(), scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelColor=INK_2, labelFontSize=12, domain=False, ticks=False)),
        x=alt.X("Gewicht:Q", stack="normalize", title="Gewicht",
                axis=alt.Axis(format="%", **AXIS)),
        color=alt.Color("Modell:N", scale=colors, legend=alt.Legend(orient="bottom", title=None, labelColor=INK_2)),
        order=alt.Order("model:N"),
        tooltip=[alt.Tooltip("Land:N", title="Monat"), alt.Tooltip("Modell:N"), alt.Tooltip("Gewicht:Q", format=".0%")],
    ).properties(height=36 * len(w)).configure_view(strokeWidth=0)


def series_chart(g, best, unit):
    keep = {"y": "Gemessen", "Statisch": "Statisch (Kombination)", best: f"Bestes Einzelmodell ({LABELS[best]})"}
    c = g[g["model"].isin(["Statisch", best])].pivot_table(index="target_date", columns="model", values="mean")
    c["y"] = g.groupby("target_date")["y"].first()
    c = c.rename(columns=keep).rename_axis("Datum").reset_index().melt("Datum", var_name="Reihe", value_name="Wert")
    colors = alt.Scale(domain=list(keep.values()), range=[INK_2, BLUE, ORANGE])
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["Datum"], empty=False)
    x = alt.X("Datum:T", title=None, axis=alt.Axis(format="%d.%m. %H:%M", **AXIS))
    line = alt.Chart(c).mark_line(strokeWidth=1.8).encode(
        x=x, y=alt.Y("Wert:Q", title=unit, scale=alt.Scale(zero=False),
                     axis=alt.Axis(labelExpr="replace(format(datum.value, ',.0f'), /,/g, \"'\")", **AXIS)),
        color=alt.Color("Reihe:N", scale=colors, legend=alt.Legend(orient="bottom", title=None, labelColor=INK_2)),
        strokeDash=alt.condition(alt.datum.Reihe == "Gemessen", alt.value([1, 0]), alt.value([4, 2])))
    pts = alt.Chart(c).mark_point(filled=True, size=40).encode(
        x=x, y="Wert:Q", color=alt.Color("Reihe:N", scale=colors, legend=None),
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("Datum:T", format="%d.%m.%Y %H:%M"), alt.Tooltip("Reihe:N"),
                 alt.Tooltip("Wert:Q", format=",.0f")]).add_params(nearest)
    rule = alt.Chart(c).mark_rule(color=GRID).encode(x=x).transform_filter(nearest)
    return (rule + line + pts).properties(height=320).configure_view(strokeWidth=0)


def scatter_chart(pts):
    c = pts.assign(Horizont=pts["h"].map(hlabel),
                   Name=pts["Domäne"] + " " + pts["Serie"].str.replace("USDT", "").str.upper())
    colors = alt.Scale(domain=["Strom", "Wind", "Volatilität"], range=[BLUE, TEAL, ORANGE])
    tip = [alt.Tooltip("Name:N", title="Serie"), alt.Tooltip("Horizont:N"),
           alt.Tooltip("Korrelation:Q", format=".2f"),
           alt.Tooltip("Obergrenze %:Q", title="Obergrenze ex post (%)", format=".1f"),
           alt.Tooltip("Statisch %:Q", title="Statisch erreicht (%)", format=".1f"),
           alt.Tooltip("modellspezifisch %:Q", title="modellspez. Fehleranteil (%)", format=".0f")]
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#c3c2b7").encode(y="y:Q")
    dots = alt.Chart(c).mark_point(filled=True, size=90, opacity=0.9).encode(
        x=alt.X("Korrelation:Q", title="Mittlere Fehlerkorrelation zwischen den FMs",
                scale=alt.Scale(zero=False), axis=alt.Axis(**AXIS)),
        y=alt.Y("Obergrenze %:Q", title="Möglicher Gewinn durch feste Gewichte (%)", axis=alt.Axis(**AXIS)),
        color=alt.Color("Domäne:N", scale=colors, legend=alt.Legend(orient="bottom", title=None, labelColor=INK_2)),
        shape=alt.Shape("Horizont:N", scale=alt.Scale(domain=["1 Stunde", "24 Stunden"], range=["circle", "square"]),
                        legend=alt.Legend(orient="bottom", title=None, labelColor=INK_2)),
        tooltip=tip)
    return (zero + dots).properties(height=360).configure_view(strokeWidth=0)


# =====================================================================================
# Ansicht
# =====================================================================================
def p_text(p):
    if not np.isfinite(p):
        return "–"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def headline(tab, best, metric):
    a, s, g = tab.loc["Auswahl"], tab.loc["Statisch"], tab.loc["Gate linear"]
    cells = [
        ("Auswahl (bestes im Training)", f"{a['Fehler']:.2f}&nbsp;%",
         f"{metric}; ex post bestes Modell: {LABELS[best]} {tab.loc[best, 'Fehler']:.2f}&nbsp;%", ""),
        ("Statisch (feste Gewichte)", f"{s['vs_auswahl']:+.1f}&nbsp;%",
         f"vs. Auswahl ({s['Fehler']:.2f}&nbsp;%), {p_text(s['p_auswahl'])}", " is-forecast"),
        ("Gate linear", f"{g['vs_auswahl']:+.1f}&nbsp;%",
         f"vs. Auswahl ({g['Fehler']:.2f}&nbsp;%), {p_text(g['p_auswahl'])}", " is-forecast"),
    ]
    html = "".join(f"""<div class="fc-cell"><div class="fc-when">{w}</div>
                   <div class="fc-value{cls}">{v}</div><div class="fc-range">{sub}</div></div>"""
                   for w, v, sub, cls in cells)
    st.markdown(f'<div class="fc-grid">{html}</div>', unsafe_allow_html=True)


def domain_view(domain):
    cfg = DOMAINS[domain]
    r = load_res(cfg["file"], cfg["loss"])
    metric = cfg["metric"]

    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        h = st.segmented_control("Horizont", [1, 24], default=1, format_func=lambda h: f"{hlabel(h)} voraus",
                                 key=f"res_h_{domain}") or 1
    with c2:
        land_opts = ["alle"] + list(cfg["countries"])
        sid = st.selectbox("Land", land_opts, key=f"res_sid_{domain}",
                           format_func=lambda s: "Alle Länder" if s == "alle" else cfg["countries"][s])
    with c3:
        pool = st.selectbox("Experten-Pool", list(POOLS), format_func=POOLS.get, key=f"res_pool_{domain}")

    tab, best = loss_table(r, pool, h, sid)
    headline(tab, best, metric)

    st.subheader("Fehler je Methode", divider=False)
    order = [m for m in COMBOS + FMS + CLASSIC if m in tab.index]
    order = sorted(order, key=lambda m: tab.loc[m, "Fehler"])
    st.altair_chart(error_chart(tab, metric, order), width="stretch")
    metric_txt = ("MAPE: mittlerer absoluter Fehler in % der Last." if domain == "Strom" else
                  "sMAE: mittlerer absoluter Fehler in % des mittleren Windniveaus des Landes "
                  "(MAPE wäre bei Flaute unbrauchbar).")
    st.caption(f"{metric_txt} Blau: feste Gewichte, grün: Gates, violett: einfache Regeln, grau: einzelne Modelle. "
               f"Walk-Forward wie in {cfg['notebook']}: jeden Monat neu trainiert, ausgewertet Nov. 2025 bis Feb. 2026.")
    with st.expander("Als Tabelle anzeigen (mit Diebold-Mariano-Tests)"):
        t = tab.reindex(order)
        st.dataframe(pd.DataFrame({
            metric: t["Fehler"].map(lambda x: f"{x:.3f}"),
            "Δ vs. Auswahl": t["vs_auswahl"].map(lambda x: f"{x:+.1f} %"),
            "p (vs. Auswahl)": t["p_auswahl"].map(p_text),
            f"Δ vs. {LABELS[best]}": t["vs_best"].map(lambda x: f"{x:+.1f} %"),
            f"p (vs. {LABELS[best]})": t["p_best"].map(p_text),
        }).rename(index=LABELS), width="stretch")

    st.subheader("Gewichte der festen Kombination", divider=False)
    w = load_weights(domain)
    if w is None:
        st.info(f"Die Gewichte passen nicht zu den Ergebnissen. {cfg['wts']} neu aus {cfg['notebook']} erzeugen.")
    else:
        pool_models = [m for m in FMS + CLASSIC if m in w and w.loc[w["pool"] == pool, m].notna().any()]
        ws = w[(w["pool"] == pool) & (w["h"] == h) & (w["model"] == "Statisch")]
        months = pd.to_datetime(ws["target_date"]).dt.to_period("M")
        by = ws.groupby(months)[pool_models].mean()
        by.index = [f"{p.start_time:%m.%Y}" for p in by.index]
        by.loc["Mittel"] = ws[pool_models].mean()
        by = by.rename_axis("Land").reset_index()
        st.altair_chart(weights_chart(by, pool_models), width="stretch", height=36 * len(by) + 90)
        st.caption("«Statisch» lernt jeden Monat einen festen Gewichtsvektor, gemeinsam für alle Länder. "
                   "Ein Balken = ein Walk-Forward-Monat. Stabile Gewichte heissen: Die Mischung ist kein Zufall "
                   "des Trainingsfensters.")

    st.subheader("Verlauf", divider=False)
    sid_plot = sid if sid != "alle" else list(cfg["countries"])[0]
    g = r[(r["pool"] == pool) & (r["h"] == h) & (r["sid"] == sid_plot)]
    weeks = pd.date_range(g["target_date"].min().normalize(), g["target_date"].max(), freq="7D")
    wk = st.select_slider("Woche", options=list(weeks), value=weeks[min(2, len(weeks) - 1)],
                          format_func=lambda d: f"{d:%d.%m.%Y}", key=f"res_week_{domain}")
    gw = g[(g["target_date"] >= wk) & (g["target_date"] < wk + pd.Timedelta(days=7))]
    _, best_sid = loss_table(r, pool, h, sid_plot)
    st.altair_chart(series_chart(gw, best_sid, cfg["unit"]), width="stretch")
    st.caption(f"{cfg['countries'][sid_plot]}, Prognose {hlabel(h)} voraus. Grau: gemessen. Blau: feste Kombination. "
               "Orange: bestes einzelnes Foundation Model in diesem Land (ex post).")


def comparison_view():
    st.subheader("Warum Kombinieren bei Strom hilft und bei Volatilität nicht", divider=False)
    pts = correlation_points()
    if pts.empty:
        st.info("Für den Vergleich fehlen die Ergebnisdateien.")
        return
    st.altair_chart(scatter_chart(pts), width="stretch")
    rho = spearmanr(pts["Korrelation"], pts["Obergrenze %"]).statistic
    doms = ", ".join(sorted(pts["Domäne"].unique()))
    st.caption(f"Ein Punkt = ein Land bzw. Coin × Horizont ({len(pts)} Punkte: {doms}; Pool 4 FMs). "
               "x: wie ähnlich die Fehler der Foundation Models sind. y: wie viel feste Gewichte im Eval-Zeitraum "
               f"bestenfalls gegenüber dem besten einzelnen FM gewinnen könnten (ex post). Spearman ρ = {rho:.2f}. "
               "Die Volatilität kommt aus 06 (PAXG, EUR, XRP, BNB). Notebook 08 rechnet die Korrelation auf allen "
               "Prognosen und mit BTC/ETH/SOL, deshalb weichen die Werte leicht ab.")

    dec = (pts.groupby(["Domäne", "h"])[["Korrelation", "gemeinsamer Fehler %", "modellspezifisch %",
                                          "Obergrenze %", "Statisch %"]].mean()
           .reindex(["Strom", "Wind", "Volatilität"], level=0))
    dec.index = [f"{d}, {hlabel(h)}" for d, h in dec.index]
    dec = dec.rename(columns={"gemeinsamer Fehler %": "Gemeinsamer Fehler (%)",
                              "modellspezifisch %": "Modellspezifischer Anteil (%)",
                              "Obergrenze %": "Möglicher Gewinn (%)", "Statisch %": "Erreicht von Statisch (%)"})
    fmt = {c: ("{:.2f}" if c == "Korrelation" else "{:.1f}") for c in dec.columns}
    st.dataframe(dec.style.format(fmt), width="stretch")
    st.caption("Mittel über die Länder bzw. Coins. «Erreicht von Statisch»: Gewinn der monatlich gelernten festen "
               "Gewichte gegenüber dem besten einzelnen FM (ex post gewählt), out-of-sample. Negativ = schlechter.")
    st.markdown("""
- **Gemeinsamer Fehler:** der Fehler des FM-Mittels, den alle Modelle teilen. Kein Mischen kann ihn verkleinern.
- **Modellspezifischer Anteil:** wie viel der Fehler daher kommt, dass die Modelle sich uneinig sind. Nur diesen Teil
  kann eine Kombination wegmitteln.
- **Strom** hat eine starke Tages- und Wochenstruktur. Die Architekturen (TiRex xLSTM, FlowState SSM,
  Chronos Transformer) treffen sie unterschiedlich gut, ihre Fehler sind wenig korreliert, Mischen lohnt sich.
- **Wind** liegt dazwischen: eine Stunde voraus sind die Fehler noch verschieden (kleiner Gewinn), einen Tag voraus
  fehlt allen dieselbe Information (Wetter), die Fehler sind fast identisch.
- **Volatilität** ist kaum strukturiertes Rauschen. Alle FMs irren gemeinsam, es gibt nichts zu mitteln:
  das *Forecast Combination Puzzle* (gleiche Gewichte oder das beste Einzelmodell sind schwer zu schlagen).
""")


def results_view():
    st.markdown('<p class="lead">Forschungsergebnisse aus den Notebooks, keine Live-Prognose. '
                "Dieselbe Methode wie bei den Coins, angewendet auf stündliche Stromlast und Windstrom "
                "(Energy-Charts) in vier Ländern.</p>", unsafe_allow_html=True)
    miss = missing_files()
    if miss:
        st.info("Die Ergebnisdateien liegen nur lokal (gitignored) und fehlen hier: "
                + ", ".join(f"`src/results/forecasts/{f}`" for f in miss)
                + ". Notebooks **07_electricity** und **09_wind** laufen lassen oder die Dateien von einem "
                  "Teammitglied holen.")
        return
    dom = st.segmented_control("Domäne", list(DOMAINS) + ["Vergleich"], default="Strom",
                               key="res_domain", label_visibility="collapsed") or "Strom"
    if dom == "Vergleich":
        comparison_view()
    else:
        domain_view(dom)
