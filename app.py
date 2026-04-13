# ================================================
#  Project 1: Data + Probability Analyzer
#  AI Foundations | Streamlit App
# ================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

st.set_page_config(page_title="Data + Probability Analyzer", page_icon="📊", layout="wide")

# ── Session state ────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None

# ── Sidebar navigation ───────────────────────────
st.sidebar.title("📊 Probability Analyzer")
module = st.sidebar.radio("Go to", [
    "🏠 Home",
    "📂 Module 1 – Upload & Preprocess",
    "📈 Module 2 – Statistics Dashboard",
    "🎲 Module 3 – Probability Calculator",
    "🔬 Module 4 – Simulation Lab",
])

df = st.session_state.df  # shortcut

# ================================================
#  HOME
# ================================================
if module == "🏠 Home":
    st.title("📊 Data + Probability Analyzer")
    st.markdown("**AI Foundations · Project 1** — Upload a dataset and explore statistics, probability, and simulations.")
    st.info("👈 Use the sidebar to navigate. Start with **Module 1** to upload your dataset.")
    col1, col2, col3, col4 = st.columns(4)
    for col, icon, title, desc in zip(
        [col1, col2, col3, col4],
        ["📂", "📈", "🎲", "🔬"],
        ["Upload & Preprocess", "Statistics Dashboard", "Probability Calculator", "Simulation Lab"],
        ["Upload CSV/Excel, handle missing values", "Stats, charts, correlation",
         "P(A), AND/OR, conditional, Bayes", "Coin, dice, custom simulations"],
    ):
        col.metric(f"{icon} {title}", desc)

# ================================================
#  MODULE 1 – UPLOAD & PREPROCESS
# ================================================
elif module == "📂 Module 1 – Upload & Preprocess":
    st.title("📂 Upload & Preprocess")

    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    if st.checkbox("Use demo dataset (Iris)"):
        from sklearn.datasets import load_iris
        raw = load_iris(as_frame=True).frame
        raw.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in raw.columns]
        for c in raw.columns[:3]:
            raw.loc[np.random.choice(raw.index, 6, replace=False), c] = np.nan
        st.session_state.df = raw
        st.success("Demo dataset loaded!")
    elif uploaded:
        st.session_state.df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
        st.success(f"Loaded **{uploaded.name}**")

    df = st.session_state.df
    if df is None:
        st.warning("Please upload a file or use the demo dataset.")
        st.stop()

    # Preview
    st.subheader("Preview")
    st.dataframe(df.head(10), use_container_width=True)

    # Metadata
    st.subheader("Dataset Info")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Numeric Cols", df.select_dtypes(include=np.number).shape[1])
    c4.metric("Missing Values", int(df.isnull().sum().sum()))
    st.dataframe(pd.DataFrame({
        "Column": df.columns, "Type": df.dtypes.astype(str).values,
        "Missing": df.isnull().sum().values, "Unique": df.nunique().values,
    }), use_container_width=True, hide_index=True)

    # Handle missing values
    st.subheader("Handle Missing Values")
    if df.isnull().sum().sum() == 0:
        st.success("No missing values!")
    else:
        strategy = st.selectbox("Strategy", ["Drop rows", "Fill with Mean", "Fill with Median", "Fill with Mode"])
        if st.button("Apply"):
            num = df.select_dtypes(include=np.number).columns
            if strategy == "Drop rows":
                df = df.dropna()
            elif strategy == "Fill with Mean":
                df[num] = df[num].fillna(df[num].mean())
            elif strategy == "Fill with Median":
                df[num] = df[num].fillna(df[num].median())
            else:
                df = df.fillna(df.mode().iloc[0])
            st.session_state.df = df
            st.success("Done!")

    # Column selection
    st.subheader("Select Columns for Analysis")
    selected = st.multiselect("Columns", df.columns.tolist(), default=df.columns.tolist())
    if selected:
        st.session_state.df = df[selected]
        st.info(f"{len(selected)} columns selected.")

# ================================================
#  MODULE 2 – STATISTICS DASHBOARD
# ================================================
elif module == "📈 Module 2 – Statistics Dashboard":
    st.title("📈 Statistics Dashboard")
    if df is None:
        st.warning("Upload a dataset in Module 1 first.")
        st.stop()

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Stats", "📉 Numeric Plots", "🗂️ Categorical", "🔥 Correlation"])

    with tab1:
        if not num_cols:
            st.info("No numeric columns.")
        else:
            col = st.selectbox("Column", num_cols)
            s = df[col].dropna()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean",    f"{s.mean():.3f}")
            c2.metric("Median",  f"{s.median():.3f}")
            c3.metric("Std Dev", f"{s.std():.3f}")
            c4.metric("Variance",f"{s.var():.3f}")
            c5, c6, c7, c8 = st.columns(4)
            c5.metric("Min",  f"{s.min():.3f}")
            c6.metric("Max",  f"{s.max():.3f}")
            c7.metric("Range",f"{s.max()-s.min():.3f}")
            c8.metric("Mode", f"{s.mode()[0]:.3f}")
            st.dataframe(df[num_cols].describe().T.style.format("{:.3f}"), use_container_width=True)

    with tab2:
        if not num_cols:
            st.info("No numeric columns.")
        else:
            col = st.selectbox("Column to plot", num_cols, key="plot_col")
            s = df[col].dropna()
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Histogram**")
                fig = px.histogram(df, x=col, nbins=st.slider("Bins", 5, 60, 20), template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown("**Box Plot**")
                st.plotly_chart(px.box(df, y=col, template="plotly_dark"), use_container_width=True)
            with c3:
                st.markdown("**Distribution Curve (KDE)**")
                x_range = np.linspace(s.min(), s.max(), 200)
                kde = stats.gaussian_kde(s)
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(x=x_range, y=kde(x_range), fill="tozeroy",
                                          name="KDE", line=dict(color="#4fc3f7")))
                fig3.add_trace(go.Scatter(x=x_range, y=stats.norm.pdf(x_range, s.mean(), s.std()),
                                          line=dict(color="#f06292", dash="dash"), name="Normal"))
                fig3.update_layout(template="plotly_dark", margin=dict(l=20,r=10,t=20,b=20))
                st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        if not cat_cols:
            st.info("No categorical columns.")
        else:
            col = st.selectbox("Column", cat_cols)
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "Count"]
            st.dataframe(vc, use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.bar(vc, x=col, y="Count", template="plotly_dark", title="Bar Chart"),
                            use_container_width=True)
            c2.plotly_chart(px.pie(vc, names=col, values="Count", template="plotly_dark", title="Pie Chart"),
                            use_container_width=True)

    with tab4:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns.")
        else:
            fig = px.imshow(df[num_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, template="plotly_dark", title="Correlation Heatmap")
            st.plotly_chart(fig, use_container_width=True)
            cols_sel = st.multiselect("Columns for Scatter Matrix", num_cols, default=num_cols[:min(4,len(num_cols))])
            if len(cols_sel) >= 2:
                color_by = st.selectbox("Color by", ["None"] + cat_cols)
                fig2 = px.scatter_matrix(df, dimensions=cols_sel,
                                         color=None if color_by == "None" else color_by,
                                         template="plotly_dark", opacity=0.6)
                st.plotly_chart(fig2, use_container_width=True)

# ================================================
#  MODULE 3 – PROBABILITY CALCULATOR
# ================================================
elif module == "🎲 Module 3 – Probability Calculator":
    st.title("🎲 Probability Calculator")
    if df is None:
        st.warning("Upload a dataset in Module 1 first.")
        st.stop()

    N = len(df)
    all_cols = df.columns.tolist()
    ops = [">", "<", ">=", "<=", "==", "!="]

    def get_mask(col, op, val):
        try:
            val = float(val) if pd.api.types.is_numeric_dtype(df[col]) else val
        except: pass
        m = {">": df[col]>val, "<": df[col]<val, ">=": df[col]>=val,
             "<=": df[col]<=val, "==": df[col]==val, "!=": df[col]!=val}
        return m[op]

    tab1, tab2, tab3, tab4 = st.tabs(["P(A)", "AND / OR", "Conditional", "Bayes"])

    with tab1:
        st.subheader("Basic Probability — P(A)")
        c, o, v = st.columns(3)
        col_a = c.selectbox("Column", all_cols, key="pa_col")
        op_a  = o.selectbox("Operator", ops, key="pa_op")
        val_a = v.text_input("Value", "0", key="pa_val")
        if st.button("Compute P(A)"):
            ma = get_mask(col_a, op_a, val_a)
            p_a = ma.sum() / N
            st.success(f"**P({col_a} {op_a} {val_a}) = {p_a:.4f}** ({ma.sum()} / {N} rows)")
            st.plotly_chart(px.bar(x=["P(A)", "P(not A)"], y=[p_a, 1-p_a],
                                   template="plotly_dark", text_auto=".4f"), use_container_width=True)

    with tab2:
        st.subheader("AND / OR — P(A∩B) and P(A∪B)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Condition A**")
            ca = st.selectbox("Col", all_cols, key="ao_ca")
            oa = st.selectbox("Op", ops, key="ao_oa")
            va = st.text_input("Val", "0", key="ao_va")
        with c2:
            st.markdown("**Condition B**")
            cb = st.selectbox("Col", all_cols, key="ao_cb")
            ob = st.selectbox("Op", ops, key="ao_ob")
            vb = st.text_input("Val", "0", key="ao_vb")
        if st.button("Compute"):
            ma, mb = get_mask(ca, oa, va), get_mask(cb, ob, vb)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("P(A)",    f"{ma.sum()/N:.4f}")
            c2.metric("P(B)",    f"{mb.sum()/N:.4f}")
            c3.metric("P(A∩B)", f"{(ma&mb).sum()/N:.4f}")
            c4.metric("P(A∪B)", f"{(ma|mb).sum()/N:.4f}")

    with tab3:
        st.subheader("Conditional Probability — P(A|B)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Event A**")
            ca = st.selectbox("Col", all_cols, key="cp_ca")
            oa = st.selectbox("Op", ops, key="cp_oa")
            va = st.text_input("Val", "0", key="cp_va")
        with c2:
            st.markdown("**Given B**")
            cb = st.selectbox("Col", all_cols, key="cp_cb")
            ob = st.selectbox("Op", ops, key="cp_ob")
            vb = st.text_input("Val", "0", key="cp_vb")
        if st.button("Compute P(A|B)"):
            ma, mb = get_mask(ca, oa, va), get_mask(cb, ob, vb)
            p_b = mb.sum() / N
            if p_b == 0:
                st.error("P(B) = 0. Condition B is never satisfied.")
            else:
                p_ab = (ma & mb).sum() / N
                st.success(f"**P(A|B) = {p_ab/p_b:.4f}**  (P(A∩B)={p_ab:.4f} / P(B)={p_b:.4f})")

    with tab4:
        st.subheader("Bayes' Theorem — P(A|B) = P(B|A)·P(A) / P(B)")
        c1, c2, c3 = st.columns(3)
        p_a   = c1.number_input("P(A) prior",       0.0, 1.0, 0.3, 0.01)
        p_bga = c2.number_input("P(B|A) likelihood", 0.0, 1.0, 0.8, 0.01)
        p_b   = c3.number_input("P(B) marginal",     0.001, 1.0, 0.5, 0.01)
        if st.button("Apply Bayes"):
            posterior = (p_bga * p_a) / p_b
            st.success(f"**Posterior P(A|B) = {posterior:.4f}**")
            st.plotly_chart(px.bar(x=["Prior P(A)", "Posterior P(A|B)"], y=[p_a, posterior],
                                   template="plotly_dark", text_auto=".4f",
                                   title="Prior vs Posterior"), use_container_width=True)

# ================================================
#  MODULE 4 – SIMULATION LAB
# ================================================
elif module == "🔬 Module 4 – Simulation Lab":
    st.title("🔬 Simulation Lab")
    tab1, tab2, tab3 = st.tabs(["🪙 Coin Toss", "🎲 Dice Roll", "⚙️ Custom Simulation"])

    with tab1:
        st.subheader("Coin Toss Simulation")
        n    = st.number_input("Number of tosses", 10, 100_000, 1000, 100)
        bias = st.slider("P(Heads)", 0.01, 0.99, 0.5, 0.01)
        if st.button("▶ Run", key="coin_run"):
            results = np.random.random(int(n)) < bias
            heads   = int(results.sum())
            tails   = int(n) - heads
            c1, c2, c3 = st.columns(3)
            c1.metric("Heads", heads)
            c2.metric("Tails", tails)
            c3.metric("Exp P(Heads)", f"{heads/n:.4f}")
            st.plotly_chart(px.bar(x=["Heads", "Tails"], y=[heads, tails],
                                   template="plotly_dark", title="Frequency", text_auto=True),
                            use_container_width=True)
            # Convergence
            cumulative = np.cumsum(results) / np.arange(1, int(n) + 1)
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=cumulative, mode="lines", name="Exp P(Heads)",
                                     line=dict(color="#4fc3f7")))
            fig.add_hline(y=bias, line_dash="dash", line_color="#f06292",
                          annotation_text=f"Theoretical = {bias}")
            fig.update_layout(template="plotly_dark", title="Convergence Graph",
                              xaxis_title="Tosses", yaxis_title="P(Heads)", yaxis=dict(range=[0,1]))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Dice Roll Simulation")
        n     = st.number_input("Number of rolls", 10, 100_000, 1000, 100, key="dice_n")
        faces = st.selectbox("Faces", [4, 6, 8, 10, 12, 20], index=1)
        if st.button("▶ Run", key="dice_run"):
            rolls = np.random.randint(1, faces + 1, int(n))
            unique, counts = np.unique(rolls, return_counts=True)
            exp_p  = counts / int(n)
            theo_p = np.full(len(unique), 1 / faces)
            st.dataframe(pd.DataFrame({
                "Face": unique, "Count": counts,
                "Exp P": exp_p.round(4), "Theo P": theo_p.round(4),
                "Error": np.abs(exp_p - theo_p).round(4),
            }), use_container_width=True, hide_index=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=unique, y=exp_p,  name="Experimental", marker_color="#4fc3f7"))
            fig.add_trace(go.Bar(x=unique, y=theo_p, name="Theoretical",  marker_color="#f06292", opacity=0.7))
            fig.update_layout(barmode="group", template="plotly_dark",
                              title=f"Theoretical vs Experimental (d{faces})")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Custom Probability Simulation")
        n_out = st.slider("Number of outcomes", 2, 6, 3)
        outcomes, probs = [], []
        for i, col in enumerate(st.columns(n_out)):
            outcomes.append(col.text_input(f"Outcome {i+1}", f"Event {i+1}", key=f"co_{i}"))
            probs.append(col.number_input(f"P({i+1})", 0.0, 1.0, round(1/n_out, 3), 0.01, key=f"cp_{i}"))
        if abs(sum(probs) - 1.0) > 0.01:
            st.warning(f"Probabilities sum to {sum(probs):.3f} — will be normalised.")
        n_trials = st.number_input("Trials", 100, 100_000, 5000, 100, key="ct_n")
        if st.button("▶ Run", key="cust_run"):
            norm_p = np.array(probs) / sum(probs)
            idx    = np.random.choice(len(outcomes), size=int(n_trials), p=norm_p)
            counts_arr = [(idx == i).sum() for i in range(len(outcomes))]
            exp_p_arr  = [c / int(n_trials) for c in counts_arr]
            st.dataframe(pd.DataFrame({
                "Outcome": outcomes, "Theo P": norm_p.round(4),
                "Count": counts_arr, "Exp P": [round(e, 4) for e in exp_p_arr],
                "Error": [round(abs(t-e), 4) for t, e in zip(norm_p, exp_p_arr)],
            }), use_container_width=True, hide_index=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=outcomes, y=norm_p,    name="Theoretical", marker_color="#f06292", opacity=0.7))
            fig.add_trace(go.Bar(x=outcomes, y=exp_p_arr, name="Experimental", marker_color="#4fc3f7"))
            fig.update_layout(barmode="group", template="plotly_dark", title="Theoretical vs Experimental")
            st.plotly_chart(fig, use_container_width=True)
            # Convergence
            cum     = {o: [] for o in outcomes}
            running = {o: 0  for o in outcomes}
            for i, ix in enumerate(idx):
                running[outcomes[ix]] += 1
                for o in outcomes:
                    cum[o].append(running[o] / (i + 1))
            fig2 = go.Figure()
            for i, o in enumerate(outcomes):
                color = px.colors.qualitative.Set2[i % 8]
                fig2.add_trace(go.Scatter(y=cum[o], mode="lines", name=o, line=dict(color=color, width=1.5)))
                fig2.add_hline(y=norm_p[i], line_dash="dot", line_color=color, opacity=0.4)
            fig2.update_layout(template="plotly_dark", title="Convergence Graph",
                               xaxis_title="Trials", yaxis_title="Cumulative P", yaxis=dict(range=[0,1]))
            st.plotly_chart(fig2, use_container_width=True)