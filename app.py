"""Tampilan internal, dijalankan dengan streamlit run app.py."""

import base64
import csv
import re
from html import escape as esc
import hmac
import json
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.config import ROOT, OUT
from src.database import database_url
from src.prediction import daftar_prioritas, predict_churn, show_value, LABEL, TERMS_ID
from src.agent import answer, configured

st.set_page_config(
    page_title="Sinyal · Telecom Churn Advisor", page_icon="📶", layout="wide"
)
st.html("<style>" + (ROOT / "src/style.css").read_text(encoding="utf-8") + "</style>")
ss = st.session_state


def render_icons(markup):
    def as_image(m):
        svg = m.group()
        size = 40 if "0 0 40 40" in svg else 21
        if "xmlns" not in svg:
            svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
        data = base64.b64encode(svg.encode()).decode()
        return f'<img width="{size}" height="{size}" alt="" src="data:image/svg+xml;base64,{data}">'

    return re.sub(r"<svg .*?</svg>", as_image, markup, flags=re.S)


def H(text):
    st.html(render_icons(text))


BLUE = "#295bd4"
COLORS = {"Tinggi": "#d34a52", "Sedang": "#d58316", "Rendah": "#108575"}
BG = {"Tinggi": "#fdebed", "Sedang": "#fff2d9", "Rendah": "#ddf5ee"}
TX = {"Tinggi": "#b62e42", "Sedang": "#965400", "Rendah": "#047064"}
LEVELS = list(COLORS)
PAGES = ["Ringkasan", "Prioritas kontak", "AI Advisor", "Evaluasi model"]


def number(n):
    return f"{int(n):,}".replace(",", ".")


def pct(x):
    return f"{x:.1%}".replace(".", ",")


def chip(level):
    return (
        f'<span class="chip" style="background:{BG[level]};color:{TX[level]}">'
        f'<i class="dot" style="background:{COLORS[level]}"></i>{level}</span>'
    )


def title(heading, sub):
    H(
        f'<div class="hero"><h1>{esc(heading)}</h1><div class="sub">{esc(sub)}</div></div>'
    )


def heading(t, sub=""):
    H(
        f'<h3 class="section">{esc(t)}</h3>'
        + (f'<div class="sub">{esc(sub)}</div>' if sub else "")
    )


def facts(rows):
    H(
        "<div>"
        + "".join(
            f'<div class="between fact"><span>{esc(str(k))}</span><strong>{esc(str(v))}</strong></div>'
            for k, v in rows
        )
        + "</div>"
    )


def navigate(p, cid=None):
    ss.page = p
    if cid:
        ss.selected = cid


def gate():
    pw = os.getenv("DASHBOARD_PASSWORD", "")
    if not pw or ss.get("auth"):
        return
    with st.form("login"):
        heading("Akses tim retensi")
        inp = st.text_input("Kata sandi", type="password")
        if st.form_submit_button("Masuk", type="primary"):
            if hmac.compare_digest(inp.encode(), pw.encode()):
                ss.auth = True
                st.rerun()
            st.error("Kata sandi tidak cocok.")
    st.stop()


def header():
    H("""<div class="topbar"><div class="brand">
    <svg viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg"><rect width="40" height="40" rx="12" fill="#214dc6"/>
    <path d="M10 29V24 M17 29V18 M24 29V12 M31 29V8" stroke="#fff" stroke-width="3.7" stroke-linecap="round"/>
    <circle cx="10" cy="14" r="3" fill="#82e4ca"/></svg>
    <div>Sinyal <small>TELECOM CHURN ADVISOR</small></div></div>
    <div class="status"><i class="dot"></i>Simulasi CRM &nbsp; / &nbsp; Tim retensi</div></div>""")
    with st.container(key="navigation"):
        for col, p, icon in zip(
            st.columns(4),
            PAGES,
            ["dashboard", "playlist_add_check", "forum", "analytics"],
        ):
            col.button(
                p,
                icon=f":material/{icon}:",
                key="nav" + p,
                width="stretch",
                type="primary" if p == ss.page else "secondary",
                on_click=navigate,
                args=(p,),
            )


@st.cache_data(show_spinner="Menyiapkan antrean pelanggan…")
def queue(stamp, backend):
    return daftar_prioritas()


@st.cache_data(show_spinner="Menghitung kontribusi SHAP…")
def prediction(cid, stamp):
    return predict_churn(cid)


ICONS = [
    '<circle cx="9" cy="7" r="3"/><path d="M2 20v-1c0-7 14-7 14 0v1 M16 4q6 3 0 6 M18 14q4 1 4 6"/>',
    '<path d="M12 3 2 21h20L12 3Z M12 10v4 M12 17v.3"/>',
    '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    '<path d="m12 2 8 3v6q0 7-8 11-8-4-8-11V5l8-3Z M8 11l3 3 5-5"/>',
]


def overview(df):
    title(
        "Ringkasan retensi",
        "Tentukan siapa yang perlu dihubungi lebih dulu berdasarkan estimasi risiko berhenti berlangganan.",
    )
    groups = df.risk_level.value_counts()
    for idx, (col, key) in enumerate(zip(st.columns(4), ["Total"] + LEVELS)):
        n = len(df) if not idx else groups.get(key, 0)
        color = COLORS.get(key, BLUE)
        bg = BG.get(key, "#e7eeff")
        label = "Pelanggan simulasi" if not idx else "Risiko " + key.lower()
        detail = (
            "Data uji dari " + number(REPORT["audit"]["rows_clean"]) + " pelanggan"
            if not idx
            else pct(n / len(df)) + " dari data uji"
        )
        col.html(
            render_icons(f"""<div class="kpi"><div class="card-top">{label}<span class="ico" style="background:{bg}">
        <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{ICONS[idx]}</svg></span></div>
        <div class="num">{number(n)}</div><div class="detail">{detail}</div>
        <div class="progress"><span style="width:{100 * n / len(df)}%;background:{color}"></span></div></div>""")
        )
    col1, col2 = st.columns([1.07, 1.7], gap="medium")
    with col1, st.container(key="panelDist"):
        heading("Distribusi risiko", "Porsi pelanggan per tingkat risiko")
        fig = go.Figure(
            go.Pie(
                labels=LEVELS,
                values=[groups.get(level, 0) for level in LEVELS],
                hole=0.72,
                sort=False,
                direction="clockwise",
                textinfo="none",
                rotation=0,
                marker=dict(
                    colors=list(COLORS.values()), line=dict(color="white", width=3)
                ),
                hovertemplate="%{label} · %{value} pelanggan<extra></extra>",
            )
        )
        fig.update_layout(
            height=218,
            margin=dict(l=0, r=0, t=12, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            annotations=[
                dict(
                    x=0.5,
                    y=0.52,
                    text=f"<b>{number(len(df))}</b><br><span style='font-size:12px;color:#617692'>pelanggan</span>",
                    font_size=26,
                    font_color="#162743",
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
        H(
            '<div class="legend">'
            + "".join(
                f'<span><i class="dot" style="background:{c}"></i>{level} {pct(groups.get(level, 0) / len(df))}</span>'
                for level, c in COLORS.items()
            )
            + "</div>"
        )
    with col2, st.container(key="panelContract"):
        heading(
            "Risiko menurut kontrak", "Rata-rata skor model untuk setiap jenis kontrak"
        )
        rows = (
            df.groupby("Contract").probability.agg(["mean", "size"]).sort_values("mean")
        )
        fig = go.Figure()
        labels = [TERMS_ID[k] for k in rows.index]
        fig.add_bar(
            y=labels,
            x=[1] * len(rows),
            orientation="h",
            marker_color="#eff3fc",
            width=0.44,
            hoverinfo="skip",
        )
        fig.add_bar(
            y=labels,
            x=rows["mean"],
            orientation="h",
            customdata=rows["size"],
            width=0.44,
            marker_color=["#96b4fc", "#628af0", BLUE],
            text=[pct(x) for x in rows["mean"]],
            textposition="outside",
            textfont=dict(size=15, color="#193154"),
            cliponaxis=False,
            hovertemplate="%{y} · %{customdata} pelanggan<extra></extra>",
        )
        fig.update_layout(
            height=218,
            margin=dict(l=4, r=14, t=4, b=4),
            barmode="overlay",
            barcornerradius=6,
            xaxis=dict(visible=False, range=[0, 1]),
            yaxis=dict(showgrid=False, tickfont=dict(size=14, color="#354e73")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
        highest = TERMS_ID[rows.index[-1]]
        H(
            f'<div class="detail">Skor rata-rata tertinggi pada kontrak <b>{highest.lower()}</b> · {number(rows.iloc[-1]["size"])} pelanggan</div>'
        )
    with st.container(key="panelQueue"):
        left, right = st.columns([3, 1])
        with left:
            heading(
                "5 prioritas teratas",
                "Urutan mengikuti skor risiko pelanggan, dari yang tertinggi.",
            )
        right.button(
            "Lihat antrean  →",
            type="primary",
            width="stretch",
            on_click=navigate,
            args=(PAGES[1],),
        )
        table = (
            '<div class="tablewrap"><div class="queue-header">'
            + "".join(
                f"<span>{h}</span>"
                for h in [
                    "ID pelanggan",
                    "Kontrak",
                    "Internet",
                    "Berlangganan",
                    "Skor churn",
                    "Risiko",
                ]
            )
            + "</div>"
        )
        for r in df.head(5).itertuples():
            table += f'<div class="queue-row"><b>{esc(r.customerID)}</b><span>{TERMS_ID[r.Contract]}</span><span>{show_value("InternetService", r.InternetService)}</span><span>{r.tenure} bulan</span><strong>{pct(r.probability)}</strong><div>{chip(r.risk_level)}</div></div>'
        H(table + "</div>")
    with st.expander("Cara membaca skor dan batas risiko"):
        st.write(
            "Skor berasal dari probabilitas kelas Churn = Yes. Untuk simulasi ini, risiko tinggi mulai 70%, sedang 40% sampai kurang dari 70%, dan rendah di bawah 40%. Ambang ini dapat disesuaikan dengan kapasitas tim."
        )
        st.write(
            "Data bersifat historis. Skor tinggi tidak membuktikan bahwa diskon akan mencegah pelanggan berhenti."
        )


def show_profile(cid):
    row = DF.loc[DF.customerID.eq(cid)].iloc[0]
    H(f"""<div class="focus"><div class="between"><div>
    <div class="eyebrow">Pelanggan terpilih</div><div class="id">{esc(cid)}</div></div>
    {chip(row.risk_level)}</div><div class="progress" style="background:#ffffff26">
    <span style="width:{100 * row.probability}%;background:#86dbc5"></span></div>
    <div class="between" style="padding-top:10px"><div class="detail">Skor churn · {esc(REPORT["winner"])}</div>
    <div style="font-size:22px;font-weight:650">{pct(row.probability)}</div></div></div>""")
    facts(
        [
            (LABEL[f], show_value(f, row[f]))
            for f in [
                "Contract",
                "tenure",
                "MonthlyCharges",
                "InternetService",
                "TechSupport",
                "OnlineSecurity",
            ]
        ]
    )
    with st.expander("Layanan dan pembayaran lainnya"):
        facts(
            [
                (LABEL[f], show_value(f, row[f]))
                for f in [
                    "PhoneService",
                    "MultipleLines",
                    "OnlineBackup",
                    "DeviceProtection",
                    "StreamingTV",
                    "StreamingMovies",
                    "PaperlessBilling",
                    "PaymentMethod",
                    "TotalCharges",
                ]
            ]
        )
    st.caption("Nilai tagihan mengikuti CSV. Mata uang tidak tercantum.")


def explain(cid):
    result = prediction(cid, STAMP)
    heading(
        "Faktor yang memengaruhi skor", "Lima kontribusi SHAP terbesar untuk profil ini"
    )
    top = result["top_factors"]
    maxval = max(abs(x["impact"]) for x in top) or 1
    for factor in top:
        pos = factor["impact"] > 0
        col = "#c7454f" if pos else "#108575" if factor["impact"] < 0 else "#65728a"
        direction = {"naik": "↑ Naik", "turun": "↓ Turun", "tetap": "Tetap"}[factor["direction"]]
        H(f"""<div style="padding:2px 0 4px"><div class="between" style="font-size:14px">
        <strong>{factor["label"]}</strong><span style="color:{col};font-weight:650">{direction} {abs(factor["impact"]):.3f}</span></div>
        <div class="detail">{esc(factor["value"])}</div><div class="progress" style="margin-top:7px">
        <span style="background:{col};width:{100 * abs(factor["impact"]) / maxval}%"></span></div></div>""")
    st.caption(
        "Nilai SHAP menunjukkan arah dan besar pengaruh pada keluaran model, bukan persentase atau bukti penyebab churn."
    )


def priorities():
    title(
        "Prioritas kontak",
        "Cari pelanggan atau pilih satu baris untuk melihat detail. Skor tertinggi tampil lebih dulu.",
    )
    a, b, c, d = st.columns([1.45, 1, 1, 1])
    query = a.text_input(
        "Cari ID pelanggan", placeholder="Ketik sebagian ID", max_chars=20
    )
    level = b.selectbox("Tingkat risiko", ["Semua"] + LEVELS)
    contract = c.selectbox("Kontrak", ["Semua", "Bulanan", "1 tahun", "2 tahun"])
    limit = d.selectbox(
        "Jumlah prioritas",
        [20, 50, 100, len(DF)],
        format_func=lambda n: "Semua" if n == len(DF) else str(n),
    )
    f = DF[DF.customerID.str.contains(query.strip(), case=False, regex=False)]
    if level != "Semua":
        f = f[f.risk_level.eq(level)]
    if contract != "Semua":
        f = f[f.Contract.map(TERMS_ID).eq(contract)]
    if f.empty:
        st.info("Tidak ada pelanggan yang cocok. Ubah ID atau filter.")
        return
    shortlist = f.head(limit)
    ids = shortlist.customerID.tolist()
    display = pd.DataFrame(
        {
            "ID pelanggan": ids,
            "Skor churn": (100 * shortlist.probability).round(2).tolist(),
            "Risiko": shortlist.risk_level.tolist(),
            "Kontrak": shortlist.Contract.map(TERMS_ID).tolist(),
            "Internet": shortlist.InternetService.map(TERMS_ID).tolist(),
            "Bulan": shortlist.tenure.tolist(),
            "Tagihan/bln": shortlist.MonthlyCharges.tolist(),
        }
    )
    left, right = st.columns([4, 1])
    left.caption(
        f"{number(len(shortlist))} ditampilkan dari {number(len(f))} pelanggan yang cocok."
    )
    right.download_button(
        "Ekspor CSV",
        display.to_csv(index=False, quoting=csv.QUOTE_NONNUMERIC).encode("utf-8-sig"),
        "prioritas_kontak.csv",
        "text/csv",
        width="stretch",
        icon=":material/download:",
    )
    event = st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        selection_mode="single-row",
        on_select="rerun",
        column_config={
            "Skor churn": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100
            )
        },
        height=min(365, 38 + 35 * len(ids)),
        key=f"grid-{level}-{contract}-{limit}-{query[:20]}",
    )
    if event.selection.rows and event.selection.rows[0] < len(ids):
        cid = ids[event.selection.rows[0]]
    else:
        cid = ss.selected if ss.selected in ids else ids[0]
    ss.selected = cid
    a, b = st.columns([1, 1.4], gap="medium")
    with a, st.container(key="panelCustomer"):
        show_profile(cid)
        st.button(
            "Diskusikan di AI Advisor",
            type="primary",
            width="stretch",
            on_click=navigate,
            args=(PAGES[2], cid),
            icon=":material/forum:",
        )
    with b, st.container(key="panelShap"):
        explain(cid)


def stream_text(text):
    import re

    for part in re.findall(r"\S+\s*", text):
        yield part
        time.sleep(0.012)


def show_answer(a, live=False):
    with st.chat_message("assistant"):
        st.caption(
            a["mode"] + "   ·   " + (" → ".join(a["tools"]) or "Tanpa pemanggilan tool")
        )
        if live:
            st.write_stream(stream_text(a["text"]))
        else:
            st.markdown(a["text"])
        for i, s in enumerate(a["sources"], 1):
            with st.expander(f"[{i}] {s['file']} · hlm. {s['page']}"):
                st.text(s["text"])


def advisor():
    title(
        "AI Retention Advisor",
        "Tinjau profil dan ketentuan paket sebelum menghubungi pelanggan.",
    )
    a, b = st.columns([1, 1.85], gap="medium")
    with a, st.container(key="panelCurrent"):
        options = DF.customerID.tolist()
        if ss.get("advisor_id") != ss.selected:
            ss.advisor_id = ss.selected
        cid = st.selectbox(
            "Pilih ID pelanggan", options, key="advisor_id", on_change=sync_selected
        )
        show_profile(cid)
        if st.button(
            "Kembali ke prioritas", icon=":material/arrow_back:", width="stretch"
        ):
            navigate(PAGES[1], cid)
            st.rerun()
    with b:
        active = configured()
        heading("Bantuan untuk petugas CRM")
        if active:
            st.caption(
                "API key OpenRouter terisi · Pertanyaan dikirim ke model eksternal tanpa ID pelanggan. Hindari data pribadi."
            )
        else:
            H(
                '<div class="hint">Mode lokal · Pemilihan tool memakai aturan. Profil, skor, SHAP dan kutipan PDF berasal dari data proyek. OpenRouter belum diaktifkan.</div>'
            )
        prompts = {
            "Faktor risiko": "Mengapa pelanggan ini berisiko churn?",
            "Saran penawaran": "Buat rekomendasi penawaran retensi dan cek diskon untuk pelanggan ini.",
            "Aturan pembatalan": "Apa syarat pembatalan layanan nbn?",
        }
        question = None
        for col, (short, question_text) in zip(st.columns(3), prompts.items()):
            if col.button(short, width="stretch"):
                question = question_text
        history = ss.setdefault("discussions", {}).setdefault(cid, [])
        if not history:
            with st.container(border=True):
                heading("Apa yang ingin Anda periksa?")
                st.write(
                    "Pilih pertanyaan cepat atau tulis pertanyaan sendiri. Tanpa ID, jawabannya untuk pelanggan yang sedang dipilih. "
                    "Tulis satu ID untuk menanyakan pelanggan lain, atau dua ID untuk membandingkan. Setiap pertanyaan diproses terpisah."
                )
                first, second = [c for c in options if c != cid][:2]
                st.caption(
                    f"Contoh • Mengapa {first} berisiko churn? • Bandingkan {first} dan {second} • "
                    "Bandingkan paket Everyday dan Family. Apakah ada diskon?"
                )
        for q, res in history:
            with st.chat_message("user"):
                st.text(q)
            show_answer(res)
        placeholder = st.container()
        typed = st.chat_input(
            "Tanyakan risiko, kontrak, paket, atau tulis ID pelanggan…", max_chars=500, key="input_" + cid
        )
        if history:
            st.button(
                "Bersihkan percakapan", icon=":material/delete_sweep:", on_click=history.clear
            )
        question = typed or question
        if question:
            with placeholder:
                with st.chat_message("user"):
                    st.text(question)
                with st.spinner("Memeriksa data dan sumber…"):
                    try:
                        result = answer(question, cid)
                    except Exception:
                        st.error(
                            "Data atau indeks tidak dapat diakses. Periksa koneksi layanan dan jalankan ulang pipeline."
                        )
                        return
                history.append((question, result))
                del history[:-10]
                show_answer(result, live=True)
            st.rerun()


def sync_selected():
    ss.selected = ss.advisor_id


def evaluation():
    title(
        "Evaluasi model",
        "Pemenang dipilih berdasarkan ROC-AUC validasi. Data uji digunakan setelah model terpilih.",
    )
    r = REPORT
    test = r["test"]
    with st.container(key="panelEval"):
        heading(
            f"{r['winner']} · Model versi {r['registered_version']}",
            "Hasil pengujian pada " + number(r["split"]["test"]) + " pelanggan",
        )
        for c, (k, v) in zip(
            st.columns(5),
            [
                ("ROC-AUC", "roc_auc"),
                ("Recall", "recall"),
                ("F1", "f1"),
                ("Presisi", "precision"),
                ("Presisi 20 teratas", "precision_at_20"),
            ],
        ):
            c.metric(k, f"{test[v]:.3f}" if k == "ROC-AUC" else pct(test[v]))
        x = round(test["precision_at_20"] * 20)
        H(
            f'<div class="hint">{x} dari 20 pelanggan dengan skor tertinggi tercatat churn pada data historis. Proporsi churn pada seluruh data uji sebesar {pct(r["baseline"])}. Efek penawaran diskon belum diuji.</div>'
        )
    left, right = st.columns([1.55, 1])
    with left, st.container(key="panelValidation"):
        heading("Perbandingan pada data validasi")
        comp = (
            pd.DataFrame.from_dict(r["candidates"], orient="index")[
                ["roc_auc", "recall", "f1", "precision", "precision_at_20"]
            ]
            .astype(float)
            .sort_values("roc_auc", ascending=False)
        )
        comp.columns = ["ROC-AUC", "Recall", "F1", "Presisi", "P@20"]
        st.dataframe(comp.style.format("{:.4f}"), width="stretch")
        st.caption(
            "ROC-AUC menilai kemampuan mengurutkan risiko. Recall, F1, dan presisi dihitung pada ambang 50%. P@20 adalah presisi untuk 20 skor tertinggi."
        )
    with right, st.container(key="panelMatrix"):
        heading("Matriks hasil uji", "Baris = aktual · kolom = prediksi")
        st.dataframe(
            pd.DataFrame(
                r["matrix"], index=["Bertahan", "Churn"], columns=["Bertahan", "Churn"]
            ),
            width="stretch",
        )
        st.caption(
            "Model dapat melewatkan sebagian pelanggan yang churn. Skor dipakai untuk menyusun prioritas tinjauan manusia."
        )
    with st.expander("Audit data, fitur, dan eksperimen MLflow"):
        st.write(
            f"CSV {number(r['audit']['rows_raw'])} baris · {r['audit']['new_accounts_zero_charge']} TotalCharges kosong diisi 0 untuk tenure 0. Pembagian stratified dengan seed {r['seed']}."
        )
        facts(
            [
                ("Latih", number(r["split"]["train"])),
                ("Validasi", number(r["split"]["valid"])),
                ("Uji", number(r["split"]["test"])),
                ("Model registry", r["model_uri"]),
            ]
        )
        st.caption("Fitur layanan dan tagihan")
        st.write("ID, label churn, gender, usia senior, pasangan dan tanggungan dikecualikan dari prediksi.")
        st.write(", ".join(r["features"]))
        st.json({k: v["run_id"] for k, v in r["candidates"].items()})
        st.download_button(
            "Unduh hasil eksperimen",
            json.dumps(r, indent=2),
            "report.json",
            "application/json",
        )


gate()
if not all((OUT / f).is_file() for f in ["model.joblib", "report.json", "index.json"]):
    st.warning(
        "Hasil pelatihan atau indeks PDF belum tersedia. Periksa log dengan docker compose logs pipeline."
    )
    st.stop()
REPORT = json.loads((OUT / "report.json").read_text())
STAMP = (OUT / "model.joblib").stat().st_mtime_ns
DB = database_url().get_backend_name()
DF = queue(STAMP, DB)
ss.setdefault("page", PAGES[0])
ss.setdefault("selected", DF.iloc[0].customerID)
if ss.selected not in DF.customerID.values:
    ss.selected = DF.iloc[0].customerID
header()
[overview, lambda _: priorities(), lambda _: advisor(), lambda _: evaluation()][
    PAGES.index(ss.page)
](DF)
H(
    f'<div class="foot">Sinyal · Data historis Telco Customer Churn · {"PostgreSQL" if DB.startswith("postgres") else "SQLite"} · Qdrant · Referensi Superloop untuk simulasi. Identitas penyedia asli tidak tercantum di CSV.</div>'
)
if os.getenv("DASHBOARD_PASSWORD") and st.button("Keluar"):
    ss.clear()
    st.rerun()
