"""
pages/Evaluation.py - dashboard for the reports saved by evaluate.py.

Streamlit shows every file in the pages/ folder as an extra page in the sidebar,
so this appears next to the chat page automatically.
Run an evaluation first:  python evaluate.py --course "culture digitale"
"""
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")

RESULTS_DIR = Path("eval_results")

# Teal = good, amber = so-so, rust = bad, slate = neutral/compare baseline
TEAL, SLATE, AMBER, RUST = "#0E7C86", "#9AAEB6", "#E0A458", "#C8553D"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700&display=swap');
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3 { font-family: 'Manrope', sans-serif; }
h1 { letter-spacing: -0.02em; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def fit(fn, *args, **kwargs):
    """Stretch to the container on new Streamlit versions, fall back on older ones."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:  # noqa: BLE001
        return fn(*args, use_container_width=True, **kwargs)


def pct(x):
    return f"{x * 100:.0f}%"


def ks_of(run):
    return sorted(int(k.split("@")[1]) for k in run["summary"] if k.startswith("hit@"))


def main_k_of(ks):
    return 5 if 5 in ks else ks[-1]


def run_label(run):
    cfg = run["config"]
    when = datetime.strptime(cfg["timestamp"], "%Y%m%d_%H%M%S").strftime("%d %b, %H:%M")
    mode = "with judge" if cfg.get("judge") else "with answers" if cfg.get("generate") else "retrieval only"
    return f"{when} - {mode} - chunk {cfg['chunk_size']}, top-{cfg['top_k']}"


def load_runs():
    runs = {}
    for path in sorted(RESULTS_DIR.glob("eval_*.json"), reverse=True):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            runs[run_label(run)] = run
        except Exception:  # noqa: BLE001  (skip unreadable or partial files)
            continue
    return runs


def run_metrics(run, ids=None):
    """name -> value (fraction, except MRR and correctness which are plain numbers).
    ids: only count these question ids (used to compare runs on the same questions)."""
    df = pd.DataFrame(run["results"])
    if ids is not None:
        df = df[df["id"].isin(ids)]
    out = {}
    for k in ks_of(run):
        out[f"Hit@{k}"] = df[f"hit@{k}"].mean()
    out["MRR"] = df["rr"].mean()
    if "cites_gold_page" in df:
        out["Cites the right page"] = df["cites_gold_page"].mean()
    if "correctness" in df and df["correctness"].notna().any():
        out["Average correctness (0-2)"] = df["correctness"].mean()
        out["Fully correct"] = (df["correctness"] == 2).mean()
        out["Grounded"] = df["grounded"].dropna().astype(bool).mean()
    oos = run.get("out_of_scope") or []
    if oos:
        out["Out-of-scope refused"] = pd.DataFrame(oos)["refused"].mean()
    return out


_BAR_CSS = """
<style>
.barrow { display:flex; align-items:center; margin:5px 0; font-size:12px; }
.barlabel { width:260px; min-width:260px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.barback { flex:1; height:14px; background:#eef2f4; border-radius:7px; position:relative; margin-left:10px; }
.barfill { position:absolute; left:0; top:0; height:100%; background:#0E7C86; border-radius:7px; }
.barval { width:44px; font-size:12px; margin-left:6px; text-align:right; }
</style>
"""


def fmt(name, value):
    return f"{value:.2f}" if name in ("MRR", "Average correctness (0-2)") else pct(value)


def render_bar_chart(items, height=260, color="#0E7C86", fmt_str="{:.0%}", colors=None):
    """Horizontal bar chart as raw HTML/CSS — no Altair, works on Python 3.14 / Streamlit Cloud.

    items: list of (label, value), rendered top -> bottom as given.
    colors: optional list of hex colors, one per item.
    """
    if not items:
        return
    if colors is None:
        colors = [color] * len(items)
    mx = max(v for _, v in items) or 1.0
    cards = []
    for (label, v), c in zip(items, colors):
        w = int((v / mx) * 100)
        cards.append(
            '<div class="barrow">'
            f'<div class="barlabel">{label}</div>'
            f'<div class="barback"><div class="barfill" style="width:{w}%; background:{c};"></div></div>'
            f'<div class="barval">{fmt_str.format(v)}</div>'
            "</div>"
        )
    inner = "".join(cards)
    st.markdown(_BAR_CSS, unsafe_allow_html=True)
    st.markdown(
        f'<div style="max-height:{height}px; overflow-y:auto;">{inner}</div>',
        unsafe_allow_html=True,
    )


def delta_text(name, new, old):
    diff = new - old
    if abs(diff) < 1e-9:
        return "no change", "off"
    if name in ("MRR", "Average correctness (0-2)"):
        return f"{diff:+.2f}", "normal"
    return f"{diff * 100:+.0f} pts", "normal"


def sort_by_k(index_vals):
    """Sort 'top N' labels by their numeric N value."""
    def _k(v):
        try:
            return int(str(v).replace("top ", ""))
        except Exception:
            return 999
    return sorted(index_vals, key=_k)


# ----------------------------------------------------------------------------
# Load runs
# ----------------------------------------------------------------------------
st.title("Evaluation")

runs = load_runs()
if not runs:
    st.info(
        "No evaluation reports yet. Run this in your terminal, then refresh this page:\n\n"
        '`python evaluate.py --course "culture digitale"`\n\n'
        "Add `--generate --judge` to also test the answers (uses your API quota)."
    )
    st.stop()

with st.sidebar:
    st.header("Evaluation run")
    choice = st.selectbox("Run", list(runs), help="Newest first. Every run of evaluate.py is saved.")

run = runs[choice]
cfg, results = run["config"], run["results"]
df = pd.DataFrame(results)
ks = ks_of(run)
main_k = main_k_of(ks)
has_answers = "answer" in df
has_judge = "correctness" in df and df["correctness"].notna().any()
oos = pd.DataFrame(run.get("out_of_scope") or [])

st.caption(
    f"Course: {cfg['course']}.  {len(df)} questions.  Embeddings: {cfg['embed_model']}.  "
    f"Chunks: {cfg['chunk_size']} characters with {cfg['chunk_overlap']} overlap, top {cfg['top_k']} sent to the LLM."
    + (f"  LLM: {cfg['llm_model']}." if cfg.get("llm_model") else "")
)

tab_overview, tab_questions, tab_compare = st.tabs(["Overview", "Question by question", "Compare runs"])

# ============================================================================
# Overview
# ============================================================================
with tab_overview:
    hit_main = df[f"hit@{main_k}"].mean()
    cols = st.columns(4)
    cols[0].metric(f"Right passage in top {main_k}", pct(hit_main))
    cols[1].metric("Mean reciprocal rank", f"{df['rr'].mean():.2f}")
    cols[2].metric(f"All gold pages in top {main_k}", pct(df[f"page_recall@{main_k}"].mean()))
    if has_answers:
        cols[3].metric("Citation on the right page", pct(df["cites_gold_page"].mean()))
    if has_judge or not oos.empty:
        cols2 = st.columns(4)
        if has_judge:
            cols2[0].metric("Average correctness (0-2)", f"{df['correctness'].mean():.2f}")
            cols2[1].metric("Fully correct", pct((df["correctness"] == 2).mean()))
            cols2[2].metric("Grounded in the passages", pct(df["grounded"].dropna().astype(bool).mean()))
        if not oos.empty:
            cols2[3].metric("Out-of-scope refused", pct(oos["refused"].mean()),
                            help="Questions the course cannot answer. The tutor should say so.")

    with st.expander("How to read these numbers"):
        st.markdown(
            f"- **Right passage in top {main_k}** (Hit@{main_k}): for how many questions the page that holds the answer "
            f"is among the {main_k} chunks sent to the LLM. If this is low, the model cannot answer well, whatever its quality.\n"
            "- **Mean reciprocal rank (MRR)**: 1.0 means the right chunk is always first, 0.5 means second on average.\n"
            "- **All gold pages**: for answers spread over several pages, whether every page was found.\n"
            "- **Citation on the right page**: the answer cites a page that really contains the answer.\n"
            "- **Correctness and grounded**: an LLM grades each answer against the reference (0 wrong, 1 partial, 2 correct) "
            "and checks that it only uses the retrieved passages.\n"
            "- **Out-of-scope refused**: share of questions outside the course that the tutor declined to answer."
        )

    # ---- retrieval charts ----
    st.subheader("Does retrieval find the right passage?")
    left, right = st.columns(2)

    with left:
        st.markdown("**Success by number of chunks retrieved**")
        rows = []
        for k in ks:
            rows.append({"top": f"top {k}", "measure": "Right passage found", "value": df[f"hit@{k}"].mean()})
            rows.append({"top": f"top {k}", "measure": "All gold pages found", "value": df[f"page_recall@{k}"].mean()})
        items = []
        for k in ks:
            items.append((f"top {k} — Right passage found", df[f"hit@{k}"].mean()))
            items.append((f"top {k} — All gold pages found", df[f"page_recall@{k}"].mean()))
        render_bar_chart(items)

    with right:
        st.markdown("**Where does the right passage land in the ranking?**")

        def bucket(r):
            if pd.isna(r):
                return "Not found"
            return str(int(r)) if r <= 5 else "6 to 10"

        RANK_ORDER = ["1", "2", "3", "4", "5", "6 to 10", "Not found"]
        counts = df["first_rank"].apply(bucket).value_counts().reindex(RANK_ORDER, fill_value=0).reset_index()
        counts.columns = ["rank", "questions"]
        render_bar_chart(list(zip(counts["rank"], counts["questions"])), fmt_str="{:.0f}")

    left, right = st.columns(2)
    with left:
        st.markdown(f"**Hit@{main_k} by question type**")
        by_type = df.groupby("type")[f"hit@{main_k}"].agg(["mean", "count"]).reset_index()
        by_type["label"] = by_type["type"] + " (" + by_type["count"].astype(str) + ")"
        by_type = by_type.rename(columns={"mean": "rate"}).sort_values("rate")
        render_bar_chart(list(zip(by_type["label"], by_type["rate"])))
    with right:
        st.markdown(f"**Hit@{main_k} by source document**")
        df["_source"] = df["gold"].apply(lambda g: g[0]["source"] if g else "unknown")
        by_src = df.groupby("_source")[f"hit@{main_k}"].agg(["mean", "count"]).reset_index()
        stems = [Path(n).stem.replace("_", " ") for n in by_src["_source"]]
        shared = os.path.commonprefix(stems) if len(stems) > 1 else ""
        shared = shared[: shared.rfind(" ") + 1]  # cut on a word boundary
        by_src["label"] = [(t[len(shared):] or t) + f" ({n})" for t, n in zip(stems, by_src["count"])]
        by_src = by_src.rename(columns={"mean": "rate"}).sort_values("rate")
        render_bar_chart(list(zip(by_src["label"], by_src["rate"])))

    # ---- answer charts ----
    if has_answers:
        st.subheader("Are the answers good?")
        left, right = st.columns(2)
        with left:
            st.markdown("**Answer checks**")
            checks = [("Cites a page", df["has_citation"].mean()),
                      ("Cites the right page", df["cites_gold_page"].mean())]
            if has_judge:
                checks += [("Grounded in the passages", df["grounded"].dropna().astype(bool).mean()),
                           ("Fully correct", (df["correctness"] == 2).mean())]
            if not oos.empty:
                checks.append(("Out-of-scope refused", oos["refused"].mean()))
            order = [c[0] for c in checks]
            render_bar_chart(order and [(c[0], c[1]) for c in checks])

        with right:
            if has_judge:
                st.markdown("**Is a wrong answer a retrieval problem?**")
                tmp = df.dropna(subset=["correctness"]).copy()
                tmp["Retrieval"] = tmp[f"hit@{main_k}"].map({1.0: f"Found in top {main_k}",
                                                              0.0: "Missed"})
                tmp["Score"] = tmp["correctness"].astype(int).map({0: "0 wrong", 1: "1 partial", 2: "2 correct"})
                grouped = tmp.groupby(["Retrieval", "Score"]).size().reset_index(name="questions")
                pivot = grouped.pivot(index="Retrieval", columns="Score", values="questions").fillna(0)
                # order columns from wrong to correct, rows found-then-missed
                score_colors = {"0 wrong": RUST, "1 partial": AMBER, "2 correct": TEAL}
                items = []
                item_colors = []
                for ridx in [f"Found in top {main_k}", "Missed"]:
                    if ridx not in pivot.index:
                        continue
                    for cidx in ["0 wrong", "1 partial", "2 correct"]:
                        if cidx not in pivot.columns:
                            continue
                        items.append((f"{ridx} — {cidx}", int(pivot.loc[ridx, cidx])))
                        item_colors.append(score_colors[cidx])
                render_bar_chart(items, fmt_str="{:.0f}", colors=item_colors)
                st.caption("Wrong answers when the passage was found point to the prompt or the model. "
                           "Wrong answers when it was missed point to retrieval.")
            else:
                st.info("Run with `--judge` to grade the answers and see where errors come from.")

# ============================================================================
# Question by question
# ============================================================================
with tab_questions:
    table = pd.DataFrame({
        "ID": df["id"],
        "Type": df["type"],
        "Question": df["question"],
        "Right passage rank": df["first_rank"].apply(lambda r: "not found" if pd.isna(r) else str(int(r))),
        f"Found in top {main_k}": df[f"hit@{main_k}"].map({1.0: "Yes", 0.0: "No"}),
    })
    problem = df[f"hit@{main_k}"] == 0
    if has_answers:
        table["Cites right page"] = df["cites_gold_page"].map({True: "Yes", False: "No"})
    if has_judge:
        table["Correctness (0-2)"] = df["correctness"]
        problem = problem | (df["correctness"] < 2)

    only_problems = st.toggle(f"Show only problems ({int(problem.sum())})",
                              help="Questions where retrieval missed or the judge did not give a full score.")
    shown = table[problem] if only_problems else table
    if shown.empty:
        st.success("No problem questions in this run.")
    else:
        fit(st.dataframe, shown, hide_index=True,
            column_config={"Question": st.column_config.TextColumn(width="large")})

    st.subheader("Inspect one question")
    question_by_id = dict(zip(df["id"], df["question"]))
    default_ids = list(df["id"][problem]) + list(df["id"][~problem])
    qid = st.selectbox("Question", default_ids, format_func=lambda i: f"{i}   {question_by_id[i][:90]}")
    row = df[df["id"] == qid].iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Question**")
        st.write(row["question"])
        st.markdown("**Reference answer**")
        st.write(row["reference_answer"])
        st.markdown("**Where the answer is in the course**")
        for g in row["gold"]:
            st.write(f"{g['source']}, page {g['page']}")
    with c2:
        if has_answers and isinstance(row.get("answer"), str):
            st.markdown("**Answer given by the tutor**")
            st.write(row["answer"])
            if has_judge and pd.notna(row.get("correctness")):
                st.markdown(f"**Judge:** {int(row['correctness'])}/2, "
                            f"{'grounded' if row['grounded'] else 'not grounded'}. {row['reason']}")
        else:
            st.info("Run with `--generate` to see the tutor's answer here.")

    st.markdown(f"**Chunks retrieved** (the first {len(row['retrieved'])}, best match first)")
    chunks = pd.DataFrame(row["retrieved"])
    chunks["relevant"] = chunks["relevant"].map({True: "Yes", False: "No"})
    chunks = chunks.rename(columns={"rank": "Rank", "source": "File", "page": "Page",
                                    "relevant": "Has the answer", "snippet": "Start of the chunk"})
    fit(st.dataframe, chunks, hide_index=True)

# ============================================================================
# Compare runs
# ============================================================================
with tab_compare:
    others = [label for label in runs if label != choice]
    if not others:
        st.info("Run `evaluate.py` a second time (for example after changing the chunk size and re-indexing) "
                "to compare two runs here.")
    else:
        st.write(f"Selected run: **{choice}**")
        baseline_label = st.selectbox("Compare with (baseline)", others)
        base_run = runs[baseline_label]

        df_old = pd.DataFrame(base_run["results"])
        shared_ids = set(df["id"]) & set(df_old["id"])
        if set(df["id"]) != set(df_old["id"]):
            st.warning(f"The two runs do not cover the same questions. Only the {len(shared_ids)} questions "
                       "they share are compared below.")
        new_m, old_m = run_metrics(run, shared_ids), run_metrics(base_run, shared_ids)
        shared = [name for name in new_m if name in old_m]

        st.subheader("Metrics, selected run vs baseline")
        for start in range(0, len(shared), 4):
            cols = st.columns(4)
            for col, name in zip(cols, shared[start:start + 4]):
                text, color = delta_text(name, new_m[name], old_m[name])
                col.metric(name, fmt(name, new_m[name]), delta=text, delta_color=color)

        # what changed in the setup
        cfg_old, cfg_new = base_run["config"], run["config"]
        watched = ["embed_model", "chunk_size", "chunk_overlap", "top_k", "llm_model"]
        changed = [(k, cfg_old.get(k), cfg_new.get(k)) for k in watched if cfg_old.get(k) != cfg_new.get(k)]
        st.subheader("What changed in the setup")
        if changed:
            fit(st.dataframe, pd.DataFrame(changed, columns=["Setting", "Baseline", "Selected run"]), hide_index=True)
        else:
            st.write("Same settings in both runs.")

        # chart: hit@k for both runs
        common_ks = sorted(set(ks_of(run)) & set(ks_of(base_run)))
        if common_ks:
            st.subheader("Right passage found, by number of chunks retrieved")
            now, before = df[df["id"].isin(shared_ids)], df_old[df_old["id"].isin(shared_ids)]
            rows = []
            for k in common_ks:
                rows.append({"top": f"top {k}", "run": "Baseline", "value": before[f"hit@{k}"].mean()})
                rows.append({"top": f"top {k}", "run": "Selected run", "value": now[f"hit@{k}"].mean()})
            long = pd.DataFrame(rows)
            items = []
            item_colors = []
            for t in sort_by_k(pivot.index):
                for run_name in ["Baseline", "Selected run"]:
                    if run_name in pivot.columns:
                        items.append((f"{t} — {run_name}", float(pivot.loc[t, run_name])))
                        item_colors.append(SLATE if run_name == "Baseline" else TEAL)
            render_bar_chart(items, colors=item_colors)

            # questions whose retrieval changed
            k_cmp = 5 if 5 in common_ks else common_ks[-1]
            merged = df[["id", "question", f"hit@{k_cmp}"]].merge(
                df_old[["id", f"hit@{k_cmp}"]], on="id", suffixes=("_new", "_old"))
            fixed = merged[(merged[f"hit@{k_cmp}_new"] == 1) & (merged[f"hit@{k_cmp}_old"] == 0)]
            broken = merged[(merged[f"hit@{k_cmp}_new"] == 0) & (merged[f"hit@{k_cmp}_old"] == 1)]
            st.subheader(f"Questions that changed (top {k_cmp})")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Now found, was missed ({len(fixed)})**")
                for _, r in fixed.iterrows():
                    st.write(f"{r['id']}: {r['question']}")
            with c2:
                st.markdown(f"**Now missed, was found ({len(broken)})**")
                for _, r in broken.iterrows():
                    st.write(f"{r['id']}: {r['question']}")
