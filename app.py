"""
BITS Pilani Digital MSc Trimester 2 Apex Project
Submission by: Anaadi Dubey (2025EM1300232)

Interactive companion to Final_Notebook.ipynb (OULAD, module EEE).
Run:  pip install -r requirements.txt   then   streamlit run app.py
Data: OULAD_EEE.xlsx in this folder or its parent folder, or the seven original
OULAD CSV files in a data/ folder (https://analyse.kmi.open.ac.uk/open-dataset).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Learner Segments · N3", page_icon="🎓", layout="wide")

HERE = Path(__file__).resolve().parent
MODULE, HOLDOUT_PRESENTATION = "EEE", "2014J"
KEY = ["code_module", "code_presentation", "id_student"]
TABLES = ["studentInfo", "studentRegistration", "assessments", "studentAssessment", "vle", "studentVle"]
OUTCOMES = ["Distinction", "Pass", "Fail", "Withdrawn"]
OUTCOME_PALETTE = {"Distinction": "#1f5fae", "Pass": "#8fb8e8", "Fail": "#f2a65a", "Withdrawn": "#d0582a"}
SEGMENT_LABELS = ["Proactive broad engagers", "Steady performers", "Quiz-reliant strugglers", "Early disengagers"]
NOT_STARTED = "Not started"
SEG_PALETTE = {
    "Proactive broad engagers": "#6250d6",
    "Steady performers": "#1baf7a",
    "Quiz-reliant strugglers": "#eda100",
    "Early disengagers": "#e8559a",
    NOT_STARTED: "#9a9893",
}
GENERIC_PALETTE = ["#6250d6", "#1baf7a", "#eda100", "#e8559a", "#2a78d6", "#0e9aa7", "#b4559e", "#7a8f2a"]
ACTION_MAP = {
    "Proactive broad engagers": ("Different pacing", "Enrichment tasks and flexible deadlines."),
    "Steady performers": ("Standard support", "Keep standard support; re-check after week 10, when most of their later problems start."),
    "Quiz-reliant strugglers": ("Different content", "Guided study plan, worked examples and TMA feedback, not motivation alone."),
    "Early disengagers": ("Early intervention", "Tutor outreach by the decision point, with a re-engagement plan."),
    NOT_STARTED: ("Immediate contact", "Check access to the module website and the student's study intentions."),
}
FEATURE_SPECS = {  # name: (label, construct, raw column for what-if)
    "log_clicks": ("Clicks (log)", "Behavioural engagement", "total_clicks"),
    "active_share": ("Active-day share", "Regular, spaced study", "active_days"),
    "log_pre": ("Pre-start clicks (log)", "Preparing before day 0", "pre_clicks"),
    "entropy": ("Resource breadth", "Breadth of resource use", "entropy"),
    "forum_share": ("Forum share", "Social engagement", "forum_share"),
    "quiz_share": ("Quiz share", "Self-assessment practice", "quiz_share"),
    "lead_days": ("Days submitted early", "Planning and timeliness", "lead_days"),
    "tma_mark": ("TMA mark", "Attainment", "tma_mark"),
}
DEFAULT_FEATURES = list(FEATURE_SPECS)
INK, MUTED, GRID = "#1f2937", "#6b6a66", "#ebe9e4"

# ------------------------------------------------------------------ style
st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1350px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg, #efeafd 0%, #e8f6f0 100%); border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;}
.hero h1 {margin: 0 0 6px 0; font-size: 2.0rem; color: #1f2937;}
.hero p {margin: 0; color: #4b4a46; font-size: 1.02rem; max-width: 900px;}
.segcard {border-radius: 14px; padding: 14px 16px 12px 16px; background: #ffffff; border: 1px solid #ebe9e4; height: 100%;
          box-shadow: 0 1px 2px rgba(0,0,0,.04);}
.segcard .bar {height: 6px; border-radius: 6px; margin-bottom: 10px;}
.segcard .name {font-weight: 650; font-size: 1.0rem; color: #1f2937; margin-bottom: 2px;}
.segcard .num {font-size: 1.6rem; font-weight: 700; color: #1f2937; line-height: 1.2;}
.segcard .lbl {font-size: .78rem; color: #6b6a66; text-transform: uppercase; letter-spacing: .04em;}
.segcard .act {font-size: .86rem; color: #3b3a36; margin-top: 8px;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600; margin-top: 6px;}
div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #ebe9e4; border-radius: 14px; padding: 12px 16px;}
.note {color: #6b6a66; font-size: .86rem;}
</style>
""",
    unsafe_allow_html=True,
)


def style(fig, h=380, legend=True):
    fig.update_layout(
        template="plotly_white",
        height=h,
        margin=dict(l=10, r=10, t=95 if legend else 55, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK),
        title=dict(font=dict(size=15), y=0.985, yanchor="top", x=0, xanchor="left"),
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=12),
        )
        if legend
        else None,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_layout(showlegend=legend, uniformtext_minsize=10, uniformtext_mode="hide")
    fig.update_traces(selector=dict(type="bar"), textangle=0)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


# ------------------------------------------------------------------ data
def find_source():
    for d in [HERE / "data", HERE.parent / "data"]:
        if all((d / f"{t}.csv").exists() for t in TABLES):
            return "csv", d
    for f in [HERE / "OULAD_EEE.xlsx", HERE.parent / "OULAD_EEE.xlsx"]:
        if f.exists():
            return "xlsx", f
    return None, None


@st.cache_data(show_spinner="Reading the OULAD data (first load takes about a minute)…")
def load_data(kind, path):
    cache = HERE / ".oulad_eee_cache.pkl"
    src_time = (
        max((Path(path) / f"{t}.csv").stat().st_mtime for t in TABLES)
        if kind == "csv"
        else Path(path).stat().st_mtime
    )
    if cache.exists() and cache.stat().st_mtime > src_time:
        try:
            return pd.read_pickle(cache)
        except Exception:
            pass
    if kind == "csv":
        raw = {t: pd.read_csv(Path(path) / f"{t}.csv", na_values="?") for t in TABLES}
    else:
        raw = pd.read_excel(path, sheet_name=TABLES, na_values="?")
    d = {
        t: (raw[t][raw[t].code_module == MODULE].copy() if "code_module" in raw[t] else raw[t].copy())
        for t in TABLES
    }
    d["studentAssessment"] = d["studentAssessment"][
        d["studentAssessment"].id_assessment.isin(d["assessments"].id_assessment)
    ]
    try:
        pd.to_pickle(d, cache)
    except Exception:
        pass
    return d


@st.cache_data(show_spinner=False)
def build_features(kind, path, decision_day, drop_duplicates):
    d = load_data(kind, path)
    si, sr, asm, sa, vle, sv = (d[t] for t in TABLES)
    enr = si.merge(sr, on=KEY)
    pop = enr[~(enr.date_unregistration < decision_day)].copy()
    repeat = (pop.code_presentation == HOLDOUT_PRESENTATION) & pop.id_student.isin(
        pop[pop.code_presentation != HOLDOUT_PRESENTATION].id_student
    )
    pop = pop[~repeat]
    pop["data_split"] = np.where(pop.code_presentation == HOLDOUT_PRESENTATION, "holdout", "dev")
    v = sv.drop_duplicates() if drop_duplicates else sv
    w = v[v.date < decision_day].merge(vle[["id_site", "activity_type"]], on="id_site")
    g = w.groupby(KEY)
    F = pd.DataFrame(
        {
            "total_clicks": g.sum_click.sum(),
            "pre_clicks": w[w.date < 0].groupby(KEY).sum_click.sum(),
            "active_days": w[w.date >= 0].groupby(KEY).date.nunique(),
        }
    )
    t = w.groupby(KEY + ["activity_type"]).sum_click.sum().unstack(fill_value=0)
    p = t.div(t.sum(axis=1), axis=0)
    F["entropy"] = -(p * np.log(p.where(p > 0))).sum(axis=1)
    F["forum_share"], F["quiz_share"] = p.get("forumng", 0), p.get("quiz", 0)
    tw = asm[(asm.assessment_type == "TMA") & (asm.date < decision_day)]
    s = sa[
        sa.id_assessment.isin(tw.id_assessment)
        & (sa.is_banked == 0)
        & (sa.date_submitted < decision_day)
    ].merge(tw, on="id_assessment")
    s["lead"] = s.date - s.date_submitted
    gs = s.groupby(["code_presentation", "id_student"])
    A = pd.DataFrame(
        {
            "n_submitted": gs.size(),
            "lead_days": gs.lead.mean(),
            "weighted_mark": gs.apply(lambda x: (x.score.fillna(0) * x.weight).sum()),
        }
    ).reset_index()
    X = pop.merge(F.reset_index(), on=KEY, how="left").merge(A, on=["code_presentation", "id_student"], how="left")
    for c in ["total_clicks", "pre_clicks", "active_days", "entropy", "forum_share", "quiz_share", "n_submitted"]:
        X[c] = X[c].fillna(0)
    wsum = tw.groupby("code_presentation").weight.sum()
    X["tma_mark"] = (
        (X.weighted_mark.fillna(0) / X.code_presentation.map(wsum)).fillna(0) if len(tw) else 0.0
    )
    X["log_clicks"], X["log_pre"], X["active_share"] = np.log1p(X.total_clicks), np.log1p(X.pre_clicks), X.active_days / decision_day
    later = sv[(sv.date >= decision_day) & (sv.date < decision_day + 70)].groupby(KEY).sum_click.sum().rename("clicks_next_10w")
    X = X.join(later, on=KEY).fillna({"clicks_next_10w": 0})
    return X.reset_index(drop=True)


def cramers_v(a, b):
    tab = pd.crosstab(np.asarray(a), np.asarray(b))
    if min(tab.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(tab)[0]
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))


@st.cache_data(show_spinner="Fitting the model on the development cohorts and testing it on 2014J…")
def run_model(kind, path, decision_day, drop_duplicates, feats, k, algo, seed):
    feats = list(feats)
    X = build_features(kind, path, decision_day, drop_duplicates).copy()
    dev = (X.data_split == "dev").values
    C = X[X.total_clicks > 0].copy()
    dm = (C.data_split == "dev").values
    med = C.loc[dm, "lead_days"].median()
    med = 0.0 if np.isnan(med) else med
    C["lead_days"] = C.lead_days.fillna(med)
    lo, hi = C.loc[dm, "lead_days"].quantile([0.01, 0.99])
    C["lead_days"] = C.lead_days.clip(lo, hi)
    sc = StandardScaler().fit(C.loc[dm, feats])
    Z = sc.transform(C[feats])
    Zd = Z[dm]
    if algo == "K-Means":
        km = KMeans(k, n_init=50, random_state=seed).fit(Zd)
        lab_d, cent = km.labels_, km.cluster_centers_
    else:
        lab_d = AgglomerativeClustering(k, linkage="ward").fit_predict(Zd)
        cent = np.vstack([Zd[lab_d == c].mean(axis=0) for c in range(k)])
    dist = ((Z[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2) ** 0.5
    lab = dist.argmin(axis=1)
    lab[dm] = lab_d
    cent_df = pd.DataFrame(cent, columns=feats)
    rule_ok = k == 4 and {"log_clicks", "quiz_share", "active_share"} <= set(feats)
    if rule_ok:
        names = {cent_df.log_clicks.idxmin(): "Early disengagers"}
        r = cent_df.drop(list(names))
        names[r.quiz_share.idxmax()] = "Quiz-reliant strugglers"
        r = r.drop(r.quiz_share.idxmax())
        names[r.active_share.idxmax()] = "Proactive broad engagers"
        names[r.drop(r.active_share.idxmax()).index[0]] = "Steady performers"
        order = SEGMENT_LABELS
        colors = dict(SEG_PALETTE)
    else:
        rank = cent_df.sum(axis=1).sort_values(ascending=False).index
        names = {c: f"Group {i + 1}" for i, c in enumerate(rank)}
        order = [names[c] for c in rank]
        colors = {n: GENERIC_PALETTE[i % len(GENERIC_PALETTE)] for i, n in enumerate(order)}
        colors[NOT_STARTED] = SEG_PALETTE[NOT_STARTED]
    order = order + [NOT_STARTED]
    C["segment"] = pd.Series(lab, index=C.index).map(names)
    X["segment"] = NOT_STARTED
    X.loc[C.index, "segment"] = C.segment
    hm = ~dm
    Zh = Z[hm]
    lab_h = lab[hm]
    res = {
        "names": names,
        "order": order,
        "colors": colors,
        "feats": feats,
        "rule_names": rule_ok,
        "scaler_mean": sc.mean_.tolist(),
        "scaler_scale": sc.scale_.tolist(),
        "centroids": cent.tolist(),
        "lead_median": float(med),
        "lead_clip": [float(lo), float(hi)],
    }
    res["sil_dev"] = float(silhouette_score(Zd, lab_d))
    res["sil_hold"] = float(silhouette_score(Zh, lab_h)) if len(set(lab_h)) > 1 else float("nan")
    res["db_dev"] = float(davies_bouldin_score(Zd, lab_d))
    res["ari_transfer"] = float(
        adjusted_rand_score(lab_h, KMeans(k, n_init=50, random_state=seed).fit_predict(Zh))
    )
    H = X[X.data_split == "holdout"]
    q = np.quantile(X.loc[dev, "log_clicks"], [0.25, 0.5, 0.75])
    X["baseline_quartile"] = pd.cut(
        X.log_clicks, [-np.inf, *q, np.inf], labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    ).astype(str)
    H = X[X.data_split == "holdout"]
    res["v_seg"], res["v_base"] = cramers_v(H.segment, H.final_result), cramers_v(H.baseline_quartile, H.final_result)
    risk_dev = X[dev].groupby("segment").final_result.apply(lambda s: s.isin(["Fail", "Withdrawn"]).mean())
    overall_dev = X[dev].final_result.isin(["Fail", "Withdrawn"]).mean()
    priority = sorted(set(risk_dev[risk_dev > overall_dev].index) | {NOT_STARTED})
    res["priority"] = priority
    risk = H.final_result.isin(["Fail", "Withdrawn"])
    pr, q1 = H.segment.isin(priority), H.baseline_quartile == "Q1 lowest"
    res["risk_overall"] = float(risk.mean())
    res["pri"] = dict(
        share=float(pr.mean()),
        captured=float(risk[pr].sum() / max(risk.sum(), 1)),
        rate=float(risk[pr].mean()) if pr.any() else 0,
    )
    res["q1"] = dict(
        share=float(q1.mean()),
        captured=float(risk[q1].sum() / max(risk.sum(), 1)),
        rate=float(risk[q1].mean()) if q1.any() else 0,
    )
    C["silhouette"] = np.nan
    C.loc[C.index[hm], "silhouette"] = silhouette_samples(Zh, lab_h) if len(set(lab_h)) > 1 else 0
    C.loc[C.index[dm], "silhouette"] = silhouette_samples(Zd, lab_d)
    pca = PCA(2, random_state=seed).fit(Zd)
    P = pca.transform(Z)
    C["pc1"], C["pc2"] = P[:, 0], P[:, 1]
    res["pca_var"] = pca.explained_variance_ratio_.tolist()
    res["pca_load"] = pd.DataFrame(pca.components_.T, index=feats, columns=["PC1", "PC2"]).to_dict()
    C["z"] = list(Z)
    return X, C, res


@st.cache_data(show_spinner="Scoring k = 2 to 8 on the development set…")
def k_sweep(kind, path, decision_day, drop_duplicates, feats, algo, seed):
    X = build_features(kind, path, decision_day, drop_duplicates)
    C = X[(X.total_clicks > 0) & (X.data_split == "dev")].copy()
    med = C.lead_days.median()
    C["lead_days"] = C.lead_days.fillna(0 if np.isnan(med) else med)
    lo, hi = C.lead_days.quantile([0.01, 0.99])
    C["lead_days"] = C.lead_days.clip(lo, hi)
    Z = StandardScaler().fit_transform(C[list(feats)])
    rows = []
    for k in range(2, 9):
        if algo == "K-Means":
            m = KMeans(k, n_init=20, random_state=seed).fit(Z)
            lab, inertia = m.labels_, m.inertia_
            runs = [KMeans(k, n_init=5, random_state=s).fit_predict(Z) for s in range(6)]
            stab = min(adjusted_rand_score(runs[0], r) for r in runs[1:])
        else:
            lab = AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
            inertia = sum(((Z[lab == c] - Z[lab == c].mean(0)) ** 2).sum() for c in range(k))
            stab = np.nan
        rows.append(
            {
                "k": k,
                "Silhouette": silhouette_score(Z, lab),
                "Davies-Bouldin": davies_bouldin_score(Z, lab),
                "Inertia": inertia,
                "Min ARI across random starts": stab,
                "Cramér's V with outcome": cramers_v(lab, C.final_result),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Bootstrapping 30 resamples…")
def bootstrap_jaccard(kind, path, decision_day, drop_duplicates, feats, k, seed, B=30):
    X, C, res = run_model(kind, path, decision_day, drop_duplicates, feats, k, "K-Means", seed)
    Cd = C[C.data_split == "dev"]
    Z = np.vstack(Cd.z.values)
    base = Cd.segment.values
    rng = np.random.default_rng(seed)
    out = {s: [] for s in res["order"][:-1]}
    for b in range(B):
        idx = np.unique(rng.integers(0, len(Z), len(Z)))
        lb = KMeans(k, n_init=10, random_state=b).fit_predict(Z[idx])
        for s in out:
            A = set(idx[base[idx] == s])
            if A:
                out[s].append(max(len(A & set(idx[lb == j])) / len(A | set(idx[lb == j])) for j in range(k)))
    return {s: float(np.mean(v)) for s, v in out.items() if v}


# ------------------------------------------------------------------ sidebar
kind, path = find_source()
with st.sidebar:
    st.markdown("### ⚙️ Model settings")
    st.caption("Defaults reproduce the final report. Every change refits on 2013J + 2014B and re-tests on the 2014J holdout.")
    week = st.slider("Decision point (end of week)", 4, 12, 10, help="Inputs use activity before this point; students who withdrew earlier are excluded.")
    k = st.slider("Number of groups (k)", 2, 8, 4)
    algo = st.radio("Algorithm", ["K-Means", "Ward hierarchical"], horizontal=True)
    feats = st.multiselect("Model inputs", DEFAULT_FEATURES, DEFAULT_FEATURES, format_func=lambda f: FEATURE_SPECS[f][0])
    drop_duplicates = st.toggle("Remove duplicate click rows", False)
    seed = st.number_input("Random seed", 0, 9999, 42)
    if st.button("↺ Reset to report settings", width="stretch"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    st.divider()
    st.caption("Data: Open University Learning Analytics Dataset (Kuzilek et al., 2017), module EEE. CC BY 4.0.")

if kind is None:
    st.error(
        "Data not found. Put **OULAD_EEE.xlsx** next to `app.py` (or in its parent folder), "
        "or the seven original OULAD CSV files in a `data/` folder. Download: https://analyse.kmi.open.ac.uk/open-dataset"
    )
    st.stop()
if len(feats) < 2:
    st.warning("Choose at least two model inputs.")
    st.stop()

decision_day = week * 7
FE = tuple(feats)
X, C, R = run_model(kind, str(path), decision_day, drop_duplicates, FE, k, algo, int(seed))
ORDER, COL = R["order"], R["colors"]
H, Hc = X[X.data_split == "holdout"], C[C.data_split == "holdout"]
is_default = (
    week == 10
    and k == 4
    and algo == "K-Means"
    and list(feats) == DEFAULT_FEATURES
    and not drop_duplicates
    and seed == 42
)

# ------------------------------------------------------------------ header
st.markdown(
    f"""<div class="hero"><h1>🎓 Who needs what support, and when?</h1>
<p><b>Anaadi Dubey (2025EM1300232)</b><br>
BITS Pilani Digital MSc Trimester 2 Apex Project Submission<br><br>
Learner segmentation for module EEE of the Open University. Students are grouped by how they engage and perform
in the first {week} weeks; the model is built on the 2013J and 2014B cohorts and tested on the unseen 2014J cohort
({len(H):,} students). Final results were never used to build the groups.</p></div>""",
    unsafe_allow_html=True,
)
if not is_default:
    st.info(
        "You are viewing a **custom setting**. The final report uses: week 10, k = 4, K-Means, all 8 inputs, duplicates kept, seed 42.",
        icon="🧪",
    )

tabs = st.tabs(
    ["🏠 Overview", "📈 Data explorer", "🧩 Segments", "✅ Validation", "🔍 Error analysis", "⚖️ Fairness", "🎯 Student explorer"]
)

# ================================================================== OVERVIEW
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Holdout students", f"{len(H):,}", help="2014J students still registered at the decision point")
    c[1].metric("Silhouette (holdout)", f"{R['sil_hold']:.2f}", help="Separation from -1 to 1. About 0.2 = overlapping groups on a continuum.")
    c[2].metric("Transfer ARI", f"{R['ari_transfer']:.2f}", help="Agreement between the development model and re-clustering 2014J from scratch (1 = identical).")
    c[3].metric(
        "Outcome separation",
        f"{R['v_seg']:.3f}",
        f"{R['v_seg'] - R['v_base']:+.3f} vs click baseline",
        help="Cramér's V between group and final result on the holdout, compared with quartiles of clicks.",
    )
    c[4].metric(
        "At-risk captured",
        pct(R["pri"]["captured"], 0),
        help=f"Share of all Fail/Withdrawn holdout students who sit in the priority groups, which contain {pct(R['pri']['share'], 0)} of students.",
    )
    st.markdown("#### The groups on the unseen 2014J cohort")
    ct = pd.crosstab(H.segment, H.final_result).reindex(index=ORDER, columns=OUTCOMES, fill_value=0)
    cols = st.columns(len(ORDER))
    for col, s in zip(cols, ORDER):
        n = int(ct.loc[s].sum())
        fw = (ct.loc[s, ["Fail", "Withdrawn"]].sum() / n) if n else 0
        act = ACTION_MAP.get(s, ("Priority" if s in R["priority"] else "Monitor", "Profile in the Segments tab."))
        tag = "#fde8ef" if s in R["priority"] else "#e8f6f0"
        col.markdown(
            f"""<div class="segcard"><div class="bar" style="background:{COL[s]}"></div>
        <div class="name">{s}</div><div class="lbl">share of cohort</div><div class="num">{pct(n / len(H), 0)}</div>
        <div class="lbl">fail or withdraw</div><div class="num">{pct(fw, 0)}</div>
        <span class="pill" style="background:{tag}">{act[0]}</span><div class="act">{act[1]}</div></div>""",
            unsafe_allow_html=True,
        )
    st.write("")
    a, b = st.columns([1.15, 1])
    with a:
        sz = pd.DataFrame(
            {s: [(X[X.data_split == "dev"].segment == s).mean(), (H.segment == s).mean()] for s in ORDER},
            index=["Development (2013J+2014B)", "Holdout (2014J)"],
        ).T.reset_index(names="segment")
        sz = sz.melt("segment", var_name="cohort", value_name="share")
        fig = px.bar(
            sz,
            x="share",
            y="segment",
            color="cohort",
            barmode="group",
            orientation="h",
            color_discrete_sequence=["#c9c3f2", "#6250d6"],
            title="Same groups, same sizes in a new cohort",
        )
        fig.update_xaxes(tickformat=".0%", title="Share of students")
        fig.update_yaxes(title="", categoryorder="array", categoryarray=ORDER[::-1])
        fig.update_traces(hovertemplate="%{y}<br>%{x:.1%}<extra>%{fullData.name}</extra>")
        show(style(fig, 360))
    with b:
        comp = pd.DataFrame(
            {
                "approach": ["Priority groups", "Lowest click quartile"],
                "Share of students flagged": [R["pri"]["share"], R["q1"]["share"]],
                "Share of at-risk students captured": [R["pri"]["captured"], R["q1"]["captured"]],
            }
        ).melt("approach")
        fig = px.bar(
            comp,
            x="variable",
            y="value",
            color="approach",
            barmode="group",
            text="value",
            color_discrete_sequence=["#e8559a", "#b9b6ae"],
            title="Targeting: segmentation vs a click-count baseline",
        )
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", hovertemplate="%{x}<br>%{y:.1%}<extra>%{fullData.name}</extra>")
        fig.update_yaxes(tickformat=".0%", title="", range=[0, 1])
        fig.update_xaxes(title="")
        show(style(fig, 360))
        st.caption(f"Priority groups (development Fail/Withdrawn rate above average): {', '.join(R['priority'])}.")

# ================================================================== DATA EXPLORER
with tabs[1]:
    st.markdown("#### How does weekly activity differ by final result?")
    d = load_data(kind, str(path))
    l, r = st.columns([1, 3])
    with l:
        pres = st.multiselect("Presentations", ["2013J", "2014B", "2014J"], ["2013J", "2014B"], help="EDA in the report uses the development cohorts only.")
        stat = st.radio("Statistic", ["Mean", "Median"], horizontal=True)
        show_outcomes = st.multiselect("Outcomes", OUTCOMES, OUTCOMES)
    Xp = X[X.code_presentation.isin(pres)]
    if len(Xp) and show_outcomes:
        sv = d["studentVle"].merge(Xp[KEY + ["final_result"]], on=KEY)
        sv["week_num"] = np.floor(sv.date / 7).astype(int) + 1
        wk = sv.groupby(KEY + ["week_num"]).sum_click.sum().unstack(fill_value=0).reindex(Xp.set_index(KEY).index, fill_value=0)
        agg = wk.groupby(Xp.set_index(KEY).final_result).agg(stat.lower()).T
        agg = agg[[o for o in OUTCOMES if o in agg.columns and o in show_outcomes]].loc[-2:38]
        fig = go.Figure()
        fig.add_vrect(
            x0=0.5,
            x1=week + 0.5,
            fillcolor="#e6e1fb",
            opacity=0.6,
            line_width=0,
            annotation_text=f"model inputs (weeks 1-{week})",
            annotation_position="top left",
        )
        for o in agg.columns:
            fig.add_trace(
                go.Scatter(
                    x=agg.index,
                    y=agg[o],
                    name=o,
                    mode="lines",
                    line=dict(color=OUTCOME_PALETTE[o], width=2.6),
                    hovertemplate=f"{o}<br>week %{{x}}: %{{y:.0f}} clicks<extra></extra>",
                )
            )
        fig.update_layout(hovermode="x unified", title=f"{stat} clicks per student per week")
        fig.update_xaxes(title="Week of module (week 1 starts on day 0)")
        fig.update_yaxes(title="Clicks per student")
        with r:
            show(style(fig, 420))
    st.markdown(f"#### Distributions in the first {week} weeks")
    a, b = st.columns(2)
    with a:
        var = st.selectbox(
            "Variable",
            ["total_clicks", "active_days", "tma_mark", "lead_days", "quiz_share", "forum_share", "entropy"],
            format_func=lambda v: {
                "total_clicks": "Total clicks",
                "active_days": "Active days",
                "tma_mark": "TMA mark",
                "lead_days": "Days submitted early",
                "quiz_share": "Quiz share",
                "forum_share": "Forum share",
                "entropy": "Resource breadth",
            }[v],
        )
        logx = st.toggle("Log scale (clicks)", True) if var == "total_clicks" else False
        dd = Xp[Xp.final_result.isin(show_outcomes)].copy()
        if logx:
            dd[var] = np.log1p(dd[var])
        fig = px.histogram(
            dd,
            x=var,
            color="final_result",
            nbins=50,
            barmode="overlay",
            opacity=0.65,
            category_orders={"final_result": OUTCOMES},
            color_discrete_map=OUTCOME_PALETTE,
            title=f"{'log(1 + clicks)' if logx else var} by final result",
        )
        fig.update_xaxes(title="log(1 + clicks)" if logx else var)
        fig.update_yaxes(title="Students")
        show(style(fig, 380))
    with b:
        mix = pd.crosstab(X.code_presentation, X.final_result, normalize="index")[OUTCOMES].reset_index().melt("code_presentation")
        fig = px.bar(
            mix,
            x="code_presentation",
            y="value",
            color="final_result",
            color_discrete_map=OUTCOME_PALETTE,
            category_orders={"final_result": OUTCOMES},
            title="Outcome mix is similar across cohorts",
            text="value",
        )
        fig.update_traces(texttemplate="%{text:.0%}", textposition="inside", hovertemplate="%{x} · %{fullData.name}: %{y:.1%}<extra></extra>")
        fig.update_yaxes(tickformat=".0%", title="Share of students")
        fig.update_xaxes(title="Presentation (2014J = holdout)")
        show(style(fig, 380))

# ================================================================== SEGMENTS
with tabs[2]:
    st.markdown("#### Map of students")
    a, b = st.columns([1.6, 1])
    with a:
        which = st.radio("Show", ["Holdout (2014J)", "Development", "Both"], horizontal=True, key="map_which")
        M = C if which == "Both" else C[C.data_split == ("holdout" if which.startswith("Holdout") else "dev")]
        M = M.assign(Clicks=M.total_clicks.astype(int), Mark=M.tma_mark.round(1))
        fig = px.scatter(
            M,
            x="pc1",
            y="pc2",
            color="segment",
            color_discrete_map=COL,
            category_orders={"segment": ORDER},
            hover_data={"id_student": True, "final_result": True, "Clicks": True, "Mark": True, "pc1": False, "pc2": False, "segment": True},
            opacity=0.75,
            title="Students in the space of the model inputs (PCA, fitted on development data)",
        )
        fig.update_traces(marker=dict(size=7, line=dict(width=0.6, color="white")))
        v1, v2 = R["pca_var"]
        fig.update_xaxes(title=f"Component 1 ({v1:.0%} of variance)")
        fig.update_yaxes(title=f"Component 2 ({v2:.0%} of variance)")
        show(style(fig, 520))
    with b:
        load = pd.DataFrame(R["pca_load"]).rename(index=lambda f: FEATURE_SPECS[f][0])
        fig = px.bar(
            load.reset_index(names="input").melt("input"),
            x="value",
            y="input",
            color="variable",
            barmode="group",
            orientation="h",
            color_discrete_sequence=["#6250d6", "#1baf7a"],
            title="What the two map axes mean",
        )
        fig.update_xaxes(title="Loading")
        fig.update_yaxes(title="")
        show(style(fig, 520))
    st.caption("Points overlap at the edges of groups: the structure is a continuum, which is why the silhouette is modest. Hover a point to see the student.")
    st.markdown("#### Profiles")
    prof = pd.DataFrame(np.vstack(Hc.z.values), columns=R["feats"]).groupby(Hc.segment.values).mean().reindex([s for s in ORDER if s != NOT_STARTED])
    fig = px.imshow(
        prof.rename(columns=lambda f: FEATURE_SPECS[f][0]),
        color_continuous_scale=["#2a78d6", "#f4f2ee", "#e34948"],
        zmin=-2,
        zmax=2,
        text_auto=".2f",
        aspect="auto",
        title="Average standardised input by group (holdout). Red = above the development average",
    )
    fig.update_layout(coloraxis_colorbar=dict(title="z"))
    fig.update_xaxes(title="")
    fig.update_yaxes(title="")
    show(style(fig, 330, legend=False))
    a, b = st.columns([1, 2])
    with a:
        f = st.selectbox(
            "Compare one input across groups",
            ["total_clicks", "active_days", "pre_clicks", "entropy", "forum_share", "quiz_share", "lead_days", "tma_mark"],
            format_func=lambda v: {
                "total_clicks": "Total clicks",
                "active_days": "Active days",
                "pre_clicks": "Pre-start clicks",
                "entropy": "Resource breadth",
                "forum_share": "Forum share",
                "quiz_share": "Quiz share",
                "lead_days": "Days submitted early",
                "tma_mark": "TMA mark",
            }[v],
        )
        med = Hc.groupby("segment")[["total_clicks", "active_days", "pre_clicks", "quiz_share", "forum_share", "lead_days", "tma_mark"]].median().reindex([s for s in ORDER if s != NOT_STARTED]).round(2)
        st.dataframe(
            med.rename(
                columns={
                    "total_clicks": "Clicks",
                    "active_days": "Active days",
                    "pre_clicks": "Pre-start",
                    "quiz_share": "Quiz share",
                    "forum_share": "Forum share",
                    "lead_days": "Days early",
                    "tma_mark": "Mark",
                }
            ),
            width="stretch",
        )
        st.caption("Medians on the holdout, raw units.")
    with b:
        fig = px.box(
            Hc,
            x="segment",
            y=f,
            color="segment",
            color_discrete_map=COL,
            category_orders={"segment": ORDER},
            points=False,
            title="Distribution by group (holdout)",
        )
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="")
        fig.update_yaxes(
            title={
                "total_clicks": "Total clicks",
                "active_days": "Active days",
                "pre_clicks": "Pre-start clicks",
                "entropy": "Resource breadth",
                "forum_share": "Forum share",
                "quiz_share": "Quiz share",
                "lead_days": "Days submitted early",
                "tma_mark": "TMA mark",
            }[f]
        )
        show(style(fig, 380, legend=False))

# ================================================================== VALIDATION
with tabs[3]:
    st.markdown("#### Do the groups separate real outcomes on unseen students?")
    a, b = st.columns(2)

    def outcome_bars(col, order, title):
        ctp = pd.crosstab(H[col], H.final_result, normalize="index").reindex(index=order, columns=OUTCOMES, fill_value=0)
        n = H[col].value_counts()
        dd = ctp.reset_index(names="group").melt("group")
        fig = px.bar(
            dd,
            y="group",
            x="value",
            color="final_result",
            orientation="h",
            color_discrete_map=OUTCOME_PALETTE,
            category_orders={"final_result": OUTCOMES, "group": order},
            text="value",
            title=title,
        )
        fig.update_traces(
            texttemplate="%{text:.0%}",
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="%{y}<br>%{fullData.name}: %{x:.1%}<extra></extra>",
        )
        fig.update_xaxes(tickformat=".0%", title="Share of group", range=[0, 1])
        fig.update_yaxes(title="", ticktext=[f"{g} (n={n.get(g, 0)})" for g in order], tickvals=order)
        return style(fig, 400)

    with a:
        show(outcome_bars("segment", ORDER, f"Segments · Cramér's V = {R['v_seg']:.3f}"))
    with b:
        show(outcome_bars("baseline_quartile", ["Q4 highest", "Q3", "Q2", "Q1 lowest"], f"Baseline: click quartiles · Cramér's V = {R['v_base']:.3f}"))
    st.markdown("#### How many groups? (development set only)")
    ks = k_sweep(kind, str(path), decision_day, drop_duplicates, FE, algo, int(seed))
    metric = st.segmented_control(
        "Criterion",
        ["Silhouette", "Davies-Bouldin", "Inertia", "Min ARI across random starts", "Cramér's V with outcome"],
        default="Silhouette",
    )
    metric = metric or "Silhouette"
    fig = px.line(
        ks,
        x="k",
        y=metric,
        markers=True,
        title={
            "Silhouette": "Silhouette (higher = better separated)",
            "Davies-Bouldin": "Davies-Bouldin (lower = better)",
            "Inertia": "Inertia (look for the elbow)",
            "Min ARI across random starts": "Stability across random starts (1 = identical)",
            "Cramér's V with outcome": "Usefulness: association with final result",
        }[metric],
    )
    fig.update_traces(line=dict(color="#6250d6", width=3), marker=dict(size=10))
    fig.add_vline(x=k, line_dash="dot", line_color=MUTED, annotation_text=f"current k = {k}")
    show(style(fig, 360, legend=False))
    if metric == "Min ARI across random starts" and algo != "K-Means":
        st.caption("Ward clustering is deterministic, so random-start stability does not apply.")
    with st.expander("Bootstrap stability per group (K-Means only, about 20 seconds)"):
        if algo != "K-Means":
            st.write("Switch the algorithm to K-Means to run this check.")
        elif st.button("Run bootstrap check"):
            jac = bootstrap_jaccard(kind, str(path), decision_day, drop_duplicates, FE, k, int(seed))
            dd = pd.DataFrame({"group": list(jac), "jaccard": list(jac.values())})
            fig = px.bar(
                dd,
                x="jaccard",
                y="group",
                orientation="h",
                color="group",
                color_discrete_map=COL,
                text="jaccard",
                title="Mean Jaccard over 30 bootstrap resamples",
            )
            fig.add_vline(x=0.75, line_dash="dash", line_color=MUTED, annotation_text="stable above 0.75 (Hennig, 2007)")
            fig.update_traces(texttemplate="%{text:.2f}")
            fig.update_xaxes(range=[0, 1], title="Jaccard")
            fig.update_yaxes(title="")
            show(style(fig, 320, legend=False))

# ================================================================== ERROR ANALYSIS
with tabs[4]:
    st.markdown("#### Where is the model unsure?")
    thr = st.slider("Boundary threshold (per-student silhouette below this = uncertain label)", -0.1, 0.3, 0.05, 0.01)
    a, b = st.columns([1.5, 1])
    named = [s for s in ORDER if s != NOT_STARTED]
    with a:
        fig = px.violin(
            Hc,
            x="silhouette",
            y="segment",
            color="segment",
            color_discrete_map=COL,
            orientation="h",
            box=True,
            points=False,
            category_orders={"segment": named},
            title="How well each holdout student fits their group",
        )
        fig.add_vline(x=thr, line_dash="dash", line_color=MUTED, annotation_text="boundary")
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="Per-student silhouette")
        fig.update_yaxes(title="")
        show(style(fig, 420, legend=False))
    with b:
        e = Hc.assign(boundary=Hc.silhouette < thr, risk=Hc.final_result.isin(["Fail", "Withdrawn"]))
        bs = e.groupby("segment").boundary.mean().reindex(named).reset_index()
        fig = px.bar(
            bs,
            x="boundary",
            y="segment",
            orientation="h",
            color="segment",
            color_discrete_map=COL,
            text="boundary",
            title="Share of boundary students",
        )
        fig.update_traces(texttemplate="%{text:.0%}")
        fig.update_xaxes(tickformat=".0%", title="", range=[0, max(0.4, bs.boundary.max() + 0.1)])
        fig.update_yaxes(title="")
        show(style(fig, 260, legend=False))
        m1, m2 = st.columns(2)
        m1.metric("Fail/Withdrawn · boundary", pct(e[e.boundary].risk.mean() if e.boundary.any() else 0, 0))
        m2.metric("Fail/Withdrawn · confident", pct(e[~e.boundary].risk.mean() if (~e.boundary).any() else 0, 0))
    st.markdown(f"#### Why do some 'safe' students fail, and some 'at-risk' students pass?")
    lowrisk = [s for s in named if s not in R["priority"]]
    highrisk = [s for s in named if s in R["priority"]]
    e["group_type"] = np.select(
        [
            e.segment.isin(lowrisk) & e.risk,
            e.segment.isin(lowrisk) & ~e.risk,
            e.segment.isin(highrisk) & ~e.risk,
            e.segment.isin(highrisk) & e.risk,
        ],
        [
            "Low-risk groups · failed/withdrew",
            "Low-risk groups · passed",
            "High-risk groups · passed",
            "High-risk groups · failed/withdrew",
        ],
        "other",
    )
    dg = e[e.group_type != "other"].groupby("group_type").agg(
        n=("risk", "size"),
        before=("total_clicks", "median"),
        after=("clicks_next_10w", "median"),
        mark=("tma_mark", "median"),
    ).reset_index()
    dl = dg.melt(["group_type", "n", "mark"], ["before", "after"], var_name="period", value_name="median clicks")
    dl["period"] = dl.period.map({"before": f"Weeks 1-{week} (model input)", "after": f"Next 10 weeks (diagnosis only)"})
    fig = px.bar(
        dl,
        x="group_type",
        y="median clicks",
        color="period",
        barmode="group",
        text="median clicks",
        hover_data={"n": True, "mark": True},
        color_discrete_sequence=["#c9c3f2", "#6250d6"],
        title="Activity before and after the decision point (holdout medians)",
    )
    fig.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Median clicks")
    show(style(fig, 400))
    st.caption(
        "Students in low-risk groups who still fail usually looked fine at the decision point; their activity collapses afterwards. "
        "Re-running the segmentation later in the module is the remedy. Activity after the decision point is shown for diagnosis only and is never a model input."
    )

# ================================================================== FAIRNESS
with tabs[5]:
    st.markdown("#### Are the groups driven by behaviour or by background?")
    demo = st.segmented_control(
        "Characteristic",
        ["disability", "imd_band", "gender", "age_band", "highest_education"],
        default="disability",
        format_func=lambda v: {
            "disability": "Disability",
            "imd_band": "Deprivation band",
            "gender": "Gender",
            "age_band": "Age band",
            "highest_education": "Prior education",
        }[v],
    ) or "disability"
    vals = {c: cramers_v(H.segment, H[c].fillna("missing")) for c in ["gender", "age_band", "disability", "imd_band", "highest_education"]}
    a, b = st.columns([2, 1])
    with a:
        dd = pd.crosstab(H.segment, H[demo].fillna("missing"), normalize="index").reindex(ORDER).reset_index(names="segment").melt("segment")
        cats = sorted(dd[demo].unique(), key=str)
        seq = px.colors.sample_colorscale([[0, "#ece9fb"], [1, "#3b2a9e"]], [i / max(len(cats) - 1, 1) for i in range(len(cats))])
        fig = px.bar(
            dd,
            y="segment",
            x="value",
            color=demo,
            orientation="h",
            category_orders={"segment": ORDER, demo: cats},
            color_discrete_sequence=seq,
            title=f"Make-up of each group by {demo} (holdout)",
        )
        fig.update_xaxes(tickformat=".0%", title="Share of group")
        fig.update_yaxes(title="")
        fig.update_traces(hovertemplate="%{y}<br>%{fullData.name}: %{x:.1%}<extra></extra>", marker_line_color="white", marker_line_width=1)
        show(style(fig, 420))
    with b:
        vv = pd.DataFrame({"characteristic": list(vals), "V": list(vals.values())}).sort_values("V")
        fig = px.bar(
            vv,
            x="V",
            y="characteristic",
            orientation="h",
            text="V",
            color_discrete_sequence=["#6250d6"],
            title="Association with group (Cramér's V)",
        )
        fig.add_vline(x=0.3, line_dash="dot", line_color=MUTED, annotation_text="0.3 = moderate", annotation_position="bottom right")
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_xaxes(range=[0, 0.4], title="")
        fig.update_yaxes(title="")
        show(style(fig, 420, legend=False))
    st.caption(
        "Associations are weak, so behaviour drives the groups. Higher-risk groups still contain more disabled students and more students from deprived areas: "
        "outreach should be triggered by behaviour, never by background, and should check for accessibility barriers."
    )

# ================================================================== STUDENT EXPLORER
with tabs[6]:
    st.markdown("#### Look up a student, or try a what-if profile")
    mode = st.radio("Mode", ["What-if profile", "Holdout student"], horizontal=True)
    mean, scale, cent = np.array(R["scaler_mean"]), np.array(R["scaler_scale"]), np.array(R["centroids"])
    inv = {v: kk for kk, v in R["names"].items()}

    def to_feats(raw):
        f = {
            "log_clicks": np.log1p(raw["total_clicks"]),
            "active_share": raw["active_days"] / decision_day,
            "log_pre": np.log1p(raw["pre_clicks"]),
            "entropy": raw["entropy"],
            "forum_share": raw["forum_share"],
            "quiz_share": raw["quiz_share"],
            "lead_days": float(np.clip(raw["lead_days"], *R["lead_clip"])),
            "tma_mark": raw["tma_mark"],
        }
        return np.array([f[x] for x in R["feats"]])

    if mode == "Holdout student":
        sid = st.selectbox("Student id (2014J)", sorted(H.id_student.tolist()))
        row = X[(X.data_split == "holdout") & (X.id_student == sid)].iloc[0]
        raw = {c: row[c] for c in ["total_clicks", "active_days", "pre_clicks", "entropy", "forum_share", "quiz_share", "tma_mark"]}
        raw["lead_days"] = row.lead_days if not pd.isna(row.lead_days) else R["lead_median"]
        st.caption(f"Actual final result: **{row.final_result}** (shown for checking only; never used by the model).")
    else:
        g = st.columns(4)
        raw = {
            "total_clicks": g[0].slider("Total clicks", 0, 4000, 600, 10),
            "active_days": g[1].slider("Active days", 0, decision_day, 25),
            "pre_clicks": g[2].slider("Clicks before day 0", 0, 800, 50, 5),
            "tma_mark": g[3].slider("TMA mark (0-100)", 0, 100, 75),
            "entropy": g[0].slider("Resource breadth (entropy)", 0.0, 2.2, 1.3, 0.05),
            "forum_share": g[1].slider("Forum share", 0.0, 0.6, 0.10, 0.01),
            "quiz_share": g[2].slider("Quiz share", 0.0, 0.8, 0.15, 0.01),
            "lead_days": g[3].slider("Days submitted early", -15, 20, 2),
        }
    if raw["total_clicks"] == 0:
        seg, dist = NOT_STARTED, None
    else:
        z = (to_feats(raw) - mean) / scale
        dist = np.sqrt(((cent - z) ** 2).sum(axis=1))
        seg = R["names"][int(dist.argmin())]
    a, b = st.columns([1, 2])
    with a:
        act = ACTION_MAP.get(seg, ("Priority" if seg in R["priority"] else "Monitor", ""))
        st.markdown(
            f"""<div class="segcard"><div class="bar" style="background:{COL[seg]}"></div><div class="lbl">assigned group</div>
        <div class="num">{seg}</div><span class="pill" style="background:#f2f0eb">{act[0]}</span><div class="act">{act[1]}</div></div>""",
            unsafe_allow_html=True,
        )
        if dist is not None:
            sorted_d = np.sort(dist)
            margin = (sorted_d[1] - sorted_d[0]) / sorted_d[1] if sorted_d[1] > 0 else 0
            st.write("")
            st.metric(
                "Confidence margin",
                f"{margin:.0%}",
                help="How much closer the nearest group centre is than the second nearest. Small = boundary case: review rather than act automatically.",
            )
    with b:
        if dist is not None:
            dd = pd.DataFrame({"group": [R["names"][i] for i in range(len(dist))], "distance": dist}).sort_values("distance")
            fig = px.bar(
                dd,
                x="distance",
                y="group",
                orientation="h",
                color="group",
                color_discrete_map=COL,
                title="Distance to each group centre (smaller = more similar)",
            )
            fig.update_xaxes(title="Distance in standardised units")
            fig.update_yaxes(title="", categoryorder="total descending")
            show(style(fig, 300, legend=False))
            comp = pd.DataFrame(
                {"input": [FEATURE_SPECS[f][0] for f in R["feats"]], "This student": z, "Group centre": cent[inv[seg]]}
            ).melt("input")
            fig = px.bar(
                comp,
                x="value",
                y="input",
                color="variable",
                barmode="group",
                orientation="h",
                color_discrete_sequence=[COL[seg], "#c9c6be"],
                title="Student vs assigned group centre (standardised)",
            )
            fig.update_xaxes(title="z-score (0 = development average)")
            fig.update_yaxes(title="")
            show(style(fig, 360))
        else:
            st.info("No activity before the decision point, so this student is placed in the rule-based 'Not started' group.")

st.markdown(
    '<p class="note">Built from the same pipeline as Final_Notebook.ipynb as submitted by Anaadi Dubey (2025EM1300232) for BITS Pilani Digital MSc Trimester 2 Apex Project Submission</p>',
    unsafe_allow_html=True,
)
