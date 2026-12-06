"""Dashboard grafik, statistik penjualan harian, FP-Growth berbobot, dan rekomendasi bundling RANARA.

Jalankan:  streamlit run app.py
"""
from io import BytesIO
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import fpgrowth_ws as ws

DEFAULT_FILE = Path(__file__).parent / "data" / "data_ranara_bersih.xlsx"
DEFAULT_SHEET = "Data_Harian"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1f9d6c"
SLATE = "#64748b"
BLUE_SCALE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = [[0.0, "#e34948"], [0.5, "#f0efec"], [1.0, "#2a78d6"]]
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

st.set_page_config(
    page_title="Ranara Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def daftar_sheet_excel(file_bytes: bytes | None, path_str: str | None) -> list[str]:
    source = BytesIO(file_bytes) if file_bytes is not None else path_str
    return pd.ExcelFile(source).sheet_names


@st.cache_data
def load_data(file_bytes: bytes | None, path_str: str | None, sheet_name: str) -> tuple[pd.DataFrame, dict]:
    source = BytesIO(file_bytes) if file_bytes is not None else path_str
    return ws.muat_data_excel(source, sheet_name=sheet_name)


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=35, b=10), separators=",.")
    return fig


def show(fig, height=380):
    st.plotly_chart(style(fig, height), width="stretch")


def angka(x, desimal=0):
    return f"{x:,.{desimal}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def buat_graf_kombinasi(aturan_df: pd.DataFrame, itemset_df: pd.DataFrame, produk_total: pd.Series) -> go.Figure | None:
    """Visualisasi jaringan pola kombinasi produk dari aturan asosiasi atau itemset >= 2 produk."""
    edges = []
    if not aturan_df.empty:
        for _, row in aturan_df.head(20).iterrows():
            kiri = [p.strip() for p in str(row["Jika terjual"]).split(",") if p.strip()]
            kanan = [p.strip() for p in str(row["Maka terjual"]).split(",") if p.strip()]
            for a in kiri:
                for b in kanan:
                    if a != b:
                        edges.append((
                            a,
                            b,
                            float(row["Weighted support"]),
                            float(row["Weighted confidence"]),
                            float(row["Weighted lift"]),
                            str(row["Aturan"]),
                        ))
    elif not itemset_df.empty:
        multi = itemset_df[itemset_df["Jumlah produk"] >= 2].head(15)
        for _, row in multi.iterrows():
            items = [p.strip() for p in str(row["Itemset"]).split(",") if p.strip()]
            for idx in range(len(items)):
                for jdx in range(idx + 1, len(items)):
                    edges.append((
                        items[idx],
                        items[jdx],
                        float(row["Weighted support"]),
                        0.0,
                        1.0,
                        f"{items[idx]} & {items[jdx]}",
                    ))

    if not edges:
        return None

    # Deduplikasi pasangan (ambil bobot tertinggi untuk garis agar grafik rapi)
    terbaik = {}
    for a, b, ws_val, conf_val, lift_val, label in edges:
        key = (a, b)
        if key not in terbaik or (lift_val, conf_val, ws_val) > (terbaik[key][2], terbaik[key][1], terbaik[key][0]):
            terbaik[key] = (ws_val, conf_val, lift_val, label)

    nodes = sorted({p for a, b in terbaik for p in (a, b)})
    n_node = len(nodes)
    pos = {
        nama: (math.cos(2 * math.pi * idx / n_node), math.sin(2 * math.pi * idx / n_node))
        for idx, nama in enumerate(nodes)
    }

    fig = go.Figure()
    for (a, b), (ws_val, conf_val, lift_val, label) in terbaik.items():
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        lebar = max(1.5, min(6.0, ws_val * 10))
        warna = ORANGE if lift_val > 1.1 else BLUE
        fig.add_trace(
            go.Scatter(
                x=[x0, xm, x1],
                y=[y0, ym, y1],
                mode="lines",
                line=dict(width=lebar, color=warna),
                opacity=0.65,
                hoverinfo="text",
                hovertext=(
                    f"<b>{label}</b><br>"
                    f"WS / Support: {ws_val:.2%}<br>"
                    f"WConf / Conf: {conf_val:.2%}<br>"
                    f"WLift / Lift: {lift_val:.3f}"
                ),
                showlegend=False,
            )
        )

    derajat = {nama: sum(1 for a, b in terbaik if a == nama or b == nama) for nama in nodes}
    maks_unit = max(float(produk_total.get(nama, 1)) for nama in nodes) or 1.0
    ukuran = [20 + 26 * (float(produk_total.get(nama, 0)) / maks_unit) for nama in nodes]
    hover_node = [
        f"<b>{nama}</b><br>Total terjual: {angka(produk_total.get(nama, 0))} unit<br>Koneksi pola: {derajat[nama]}"
        for nama in nodes
    ]

    fig.add_trace(
        go.Scatter(
            x=[pos[nama][0] for nama in nodes],
            y=[pos[nama][1] for nama in nodes],
            mode="markers+text",
            text=nodes,
            textposition="top center",
            marker=dict(size=ukuran, color=BLUE, line=dict(width=2, color="#ffffff")),
            hoverinfo="text",
            hovertext=hover_node,
            showlegend=False,
        )
    )
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
        plot_bgcolor="#fafafa",
    )
    return fig


def buat_penjelasan_aturan(df_aturan: pd.DataFrame, label_metode: str) -> list[str]:
    """Hasilkan kalimat interpretasi akademis yang akurat untuk presentasi skripsi."""
    if df_aturan.empty:
        return [
            f"Pada metode **{label_metode}**, belum ada aturan asosiasi yang memenuhi batas Minimum Support dan Minimum Confidence saat ini. Turunkan salah satu ambang batas untuk melihat pola kombinasi harian."
        ]

    kalimat = []
    for _, row in df_aturan.head(3).iterrows():
        x = row["Jika terjual"]
        y = row["Maka terjual"]
        ws_pct = row["Weighted support"] * 100
        sup_pct = row["Support biasa"] * 100
        wconf_pct = row["Weighted confidence"] * 100
        wlift = row["Weighted lift"]
        kekuatan = (
            "memiliki keterkaitan harian yang positif (lebih sering muncul bersama dibanding kebetulan)"
            if wlift > 1.0 + 1e-6
            else "cenderung muncul bersama secara netral atau proporsional terhadap popularitas masing-masing produk"
        )
        kalimat.append(
            f"- **Jika `{x}` terjual → maka `{y}` juga terjual pada hari yang sama**: "
            f"Weighted Support **{ws_pct:.2f}%** (Support biasa **{sup_pct:.2f}%**), "
            f"Weighted Confidence **{wconf_pct:.2f}%**, dan Weighted Lift **{wlift:.3f}** ({kekuatan})."
        )
    return kalimat


# ---------------------------------------------------------------- State parameter (sinkron slider & angka)
if "min_sup_pct" not in st.session_state:
    st.session_state["min_sup_pct"] = 10
    st.session_state["min_sup_slider"] = 10
    st.session_state["min_sup_num"] = 10
if "min_conf_pct" not in st.session_state:
    st.session_state["min_conf_pct"] = 60
    st.session_state["min_conf_slider"] = 60
    st.session_state["min_conf_num"] = 60


def _sync_sup_slider():
    val = int(st.session_state["min_sup_slider"])
    st.session_state["min_sup_pct"] = val
    st.session_state["min_sup_num"] = val


def _sync_sup_num():
    val = int(st.session_state["min_sup_num"])
    st.session_state["min_sup_pct"] = val
    st.session_state["min_sup_slider"] = val


def _sync_conf_slider():
    val = int(st.session_state["min_conf_slider"])
    st.session_state["min_conf_pct"] = val
    st.session_state["min_conf_num"] = val


def _sync_conf_num():
    val = int(st.session_state["min_conf_num"])
    st.session_state["min_conf_pct"] = val
    st.session_state["min_conf_slider"] = val


# ---------------------------------------------------------------- Sidebar: Data, Filter & Parameter FP-Growth
st.sidebar.header("Data")
upload = st.sidebar.file_uploader(
    "Unggah Excel terbaru (opsional)",
    type=["xlsx", "xls"],
    help="Format wajib: memiliki kolom 'Tanggal' (atau sheet Input_Harian) dan kolom produk berisi angka unit terjual (>= 0).",
)

file_bytes = upload.getvalue() if upload is not None else None
path_str = str(DEFAULT_FILE) if upload is None else None
nama_sumber = upload.name if upload is not None else DEFAULT_FILE.name

if upload is None and not DEFAULT_FILE.exists():
    st.info("Unggah file Excel penjualan harian melalui panel kiri untuk memulai analisis.")
    st.stop()

try:
    sheets = daftar_sheet_excel(file_bytes, path_str)
except Exception as e:
    st.error(f"File Excel tidak dapat dibuka atau formatnya rusak. Detail: {e}")
    st.stop()

default_idx = sheets.index(DEFAULT_SHEET) if DEFAULT_SHEET in sheets else 0
sheet_terpilih = st.sidebar.selectbox(
    "Pilih sheet data harian",
    sheets,
    index=default_idx,
    help="Dataset bawaan menggunakan sheet 'Data_Harian'.",
)

try:
    data, info_data = load_data(file_bytes, path_str, sheet_terpilih)
except Exception as e:
    st.error(f"Validasi dataset gagal pada sheet '{sheet_terpilih}': {e}")
    st.stop()

st.sidebar.header("Filter")
first, last = data.index.min().date(), data.index.max().date()
rentang = st.sidebar.date_input("Rentang tanggal", (first, last), min_value=first, max_value=last)
if len(rentang) != 2:
    st.info("Pilih tanggal awal dan tanggal akhir.")
    st.stop()

semua = data.sum().sort_values(ascending=False).index.tolist()
pilih = st.sidebar.multiselect("Produk", semua, placeholder="Semua produk")
produk = pilih or semua

mask_tgl = (data.index.date >= rentang[0]) & (data.index.date <= rentang[1])
df = data.loc[mask_tgl, produk]
if df.empty:
    st.warning("Tidak ada data pada rentang tanggal yang dipilih.")
    st.stop()
if int(df.to_numpy().sum()) <= 0:
    st.warning("Total unit penjualan pada filter tanggal & produk ini adalah 0. Ubah filter untuk melanjutkan analisis.")
    st.stop()

st.sidebar.header("FP-Growth")
st.sidebar.markdown("Minimum support (%)")
sc1, sc2 = st.sidebar.columns([2, 1])
sc1.slider(
    "Slider Minimum Support",
    min_value=1,
    max_value=100,
    step=1,
    key="min_sup_slider",
    on_change=_sync_sup_slider,
    label_visibility="collapsed",
)
sc2.number_input(
    "Input Minimum Support",
    min_value=1,
    max_value=100,
    step=1,
    key="min_sup_num",
    on_change=_sync_sup_num,
    label_visibility="collapsed",
)

st.sidebar.markdown("Minimum confidence (%)")
cc1, cc2 = st.sidebar.columns([2, 1])
cc1.slider(
    "Slider Minimum Confidence",
    min_value=1,
    max_value=100,
    step=1,
    key="min_conf_slider",
    on_change=_sync_conf_slider,
    label_visibility="collapsed",
)
cc2.number_input(
    "Input Minimum Confidence",
    min_value=1,
    max_value=100,
    step=1,
    key="min_conf_num",
    on_change=_sync_conf_num,
    label_visibility="collapsed",
)

min_sup = st.session_state["min_sup_pct"] / 100.0
min_conf = st.session_state["min_conf_pct"] / 100.0

metode_utama = st.sidebar.selectbox(
    "Metode algoritma utama",
    ws.METODE,
    index=0,
    format_func=lambda m: ws.LABEL_SINGKAT.get(m, m),
)
metode_pembanding = st.sidebar.selectbox(
    "Metode pembanding",
    ws.METODE,
    index=2,
    format_func=lambda m: ws.LABEL_SINGKAT.get(m, m),
)

# ---------------------------------------------------------------- Hitung metrik & jalankan 3 metode
harian = df.sum(axis=1)
total_produk = df.sum().sort_values(ascending=False)

perbandingan = ws.bandingkan_tiga_metode(df, min_sup, min_conf)
hasil_utama = perbandingan["hasil"][metode_utama]
hasil_pembanding = perbandingan["hasil"][metode_pembanding]

excel_bytes = ws.ekspor_hasil_excel(
    df,
    min_sup,
    min_conf,
    metode_utama,
    metode_pembanding,
    perbandingan,
)

st.sidebar.download_button(
    "Unduh laporan lengkap (.xlsx)",
    data=excel_bytes,
    file_name=f"ranara_analytics_sup{st.session_state['min_sup_pct']}_conf{st.session_state['min_conf_pct']}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    width="stretch",
)

# ---------------------------------------------------------------- Header & Ringkasan Atas (gaya awal yang bersih)
st.title("📊 Ranara Analytics")
st.caption(
    f"{df.index.min():%d/%m/%Y} – {df.index.max():%d/%m/%Y} · {len(df)} hari · {len(produk)} produk"
)

if (
    info_data["baris_tanggal_tidak_valid"] > 0
    or info_data["baris_kosong_total"] > 0
    or info_data["tanggal_duplikat"] > 0
    or info_data["kolom_diabaikan"]
    or info_data.get("dikonversi_menyamping", False)
):
    with st.expander("Log validasi dataset Excel"):
        if info_data.get("dikonversi_menyamping", False):
            st.write("- Struktur sheet menyamping (`Produk / Tanggal`) otomatis dikonversi menjadi tabel harian standar (`Tanggal × Produk`).")
        st.write(f"- Baris tanpa tanggal valid yang dilewati: **{info_data['baris_tanggal_tidak_valid']}**")
        st.write(f"- Baris kosong total yang dilewati: **{info_data['baris_kosong_total']}**")
        st.write(f"- Tanggal duplikat yang digabung per hari: **{info_data['tanggal_duplikat']}**")
        if info_data["kolom_diabaikan"]:
            st.write(f"- Kolom non-produk yang diabaikan: `{', '.join(info_data['kolom_diabaikan'])}`")

k = st.columns(4)
k[0].metric("Total unit terjual", angka(harian.sum()))
k[1].metric("Rata-rata per hari", angka(harian.mean(), 1))
k[2].metric("Hari tertinggi", angka(harian.max()), f"{harian.idxmax():%d/%m/%Y}", delta_color="off", delta_arrow="off")
k[3].metric("Produk terlaris", total_produk.index[0], f"{angka(total_produk.iloc[0])} unit", delta_color="off", delta_arrow="off")

# ---------------------------------------------------------------- Tabs Utama
tab_ringkas, tab_tren, tab_waktu, tab_stat, tab_fp, tab_banding, tab_bundling, tab_data = st.tabs([
    "Ringkasan",
    "Tren Produk",
    "Pola Waktu",
    "Statistik",
    "FP-Growth",
    "Perbandingan Metode",
    "Rekomendasi Bundling",
    "Data",
])

# ---------------------------------------------------------------- Ringkasan
with tab_ringkas:
    st.subheader("Penjualan harian")
    fig = go.Figure()
    fig.add_scatter(x=harian.index, y=harian, name="Harian", line=dict(color="#9ec5f4", width=1))
    fig.add_scatter(x=harian.index, y=harian.rolling(7).mean(), name="Rata-rata 7 hari", line=dict(color=BLUE, width=2))
    fig.add_scatter(x=harian.index, y=harian.rolling(30).mean(), name="Rata-rata 30 hari", line=dict(color=ORANGE, width=2))
    fig.update_layout(hovermode="x unified", yaxis_title="Unit", legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(hoverformat="%d/%m/%Y")
    fig.update_traces(hovertemplate="%{y:.1f}")
    show(fig, 400)

    if len(harian) >= 60:
        akhir, sebelum = harian.iloc[-30:].mean(), harian.iloc[-60:-30].mean()
        st.metric(
            "Rata-rata 30 hari terakhir (dibanding 30 hari sebelumnya)",
            f"{angka(akhir, 1)} unit/hari",
            f"{angka((akhir / sebelum - 1) * 100, 1)}%" if sebelum else None,
        )

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Total per produk")
        fig = px.bar(x=total_produk.values, y=total_produk.index, orientation="h", text=total_produk.values)
        fig.update_traces(
            marker_color=BLUE,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x} unit<extra></extra>",
        )
        fig.update_layout(xaxis_title="Unit", yaxis_title=None, yaxis=dict(autorange="reversed"))
        show(fig, max(320, 28 * len(produk)))
    with kanan:
        st.subheader("Kontribusi produk")
        porsi = pd.DataFrame({"Unit": total_produk, "Porsi (%)": total_produk / max(total_produk.sum(), 1) * 100})
        porsi["Kumulatif (%)"] = porsi["Porsi (%)"].cumsum()
        st.dataframe(
            porsi.rename_axis("Produk"),
            width="stretch",
            height=max(320, 28 * len(produk)),
            column_config={
                "Porsi (%)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
                "Kumulatif (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

# ---------------------------------------------------------------- Tren produk
with tab_tren:
    c1, c2 = st.columns(2)
    periode = c1.radio("Periode", ["Harian", "Mingguan", "Bulanan"], index=1, horizontal=True)
    ukuran = c2.radio("Ukuran", ["Rata-rata per hari", "Total"], horizontal=True)
    aturan_res = {"Harian": "D", "Mingguan": "W-SUN", "Bulanan": "MS"}[periode]
    grup = df.resample(aturan_res)
    agregat = (grup.mean() if ukuran == "Rata-rata per hari" else grup.sum()).dropna()
    if ukuran == "Total" and periode != "Harian":
        st.caption("Periode pertama/terakhir bisa belum penuh sehingga totalnya tampak lebih rendah.")

    tampil = st.multiselect(
        "Produk yang ditampilkan", total_produk.index.tolist(), default=total_produk.index[:4].tolist()
    )
    if tampil:
        sama = st.checkbox("Samakan skala sumbu Y", value=False)
        panjang = agregat[tampil].rename_axis("Tanggal").reset_index().melt("Tanggal", var_name="Produk", value_name="Unit")
        baris = (len(tampil) + 1) // 2
        fig = px.line(
            panjang,
            x="Tanggal",
            y="Unit",
            facet_col="Produk",
            facet_col_wrap=2,
            category_orders={"Produk": tampil},
            facet_row_spacing=min(0.08, 0.5 / baris),
            facet_col_spacing=0.07,
        )
        fig.update_traces(line=dict(color=BLUE, width=2), hovertemplate="%{x|%d/%m/%Y}: %{y:.1f} unit<extra></extra>")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        if not sama:
            fig.update_yaxes(matches=None, showticklabels=True)
        show(fig, max(320, 260 * baris))
    else:
        st.info("Pilih minimal satu produk.")

# ---------------------------------------------------------------- Pola waktu
with tab_waktu:
    st.subheader("Rata-rata penjualan per hari dalam seminggu")
    per_hari = harian.groupby(harian.index.day_of_week).mean().reindex(range(7))
    fig = px.bar(x=HARI, y=per_hari.values, text=[angka(v, 1) if pd.notna(v) else "" for v in per_hari])
    fig.update_traces(marker_color=BLUE, textposition="outside", hovertemplate="%{x}: %{y:.1f} unit<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title="Unit/hari")
    show(fig, 340)

    st.subheader("Rata-rata penjualan harian per bulan")
    bulanan = harian.resample("MS").mean().dropna()
    fig = px.bar(x=bulanan.index.strftime("%b %Y"), y=bulanan.values)
    fig.update_traces(marker_color=BLUE, hovertemplate="%{x}: %{y:.1f} unit/hari<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title="Unit/hari")
    show(fig, 340)

    st.subheader("Peta panas: produk × bulan (rata-rata unit per hari)")
    peta = df.resample("MS").mean().dropna()[total_produk.index].T
    peta.columns = peta.columns.strftime("%b %Y")
    fig = px.imshow(peta, color_continuous_scale=BLUE_SCALE, aspect="auto", labels=dict(color="Unit/hari"))
    fig.update_traces(xgap=2, ygap=2, hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    show(fig, max(320, 28 * len(produk)))

# ---------------------------------------------------------------- Statistik
with tab_stat:
    st.subheader("Statistik deskriptif per produk (unit per hari)")
    stat = pd.DataFrame({
        "Total": df.sum(),
        "Rata-rata": df.mean(),
        "Median": df.median(),
        "Modus": df.mode().iloc[0],
        "Std. deviasi": df.std(),
        "Varians": df.var(),
        "Min": df.min(),
        "Maks": df.max(),
        "Hari terjual": (df > 0).sum(),
        "% hari terjual": (df > 0).mean() * 100,
    }).loc[total_produk.index].rename_axis("Produk")
    st.dataframe(stat.style.format(precision=2), width="stretch")
    st.download_button("Unduh statistik (CSV)", stat.to_csv().encode("utf-8-sig"), "statistik_produk.csv", "text/csv")

    st.subheader("Ringkasan total penjualan harian")
    r = st.columns(5)
    r[0].metric("Median", angka(harian.median(), 1))
    r[1].metric("Std. deviasi", angka(harian.std(), 2) if len(harian) > 1 else "–")
    r[2].metric("Kuartil 1", angka(harian.quantile(0.25), 1))
    r[3].metric("Kuartil 3", angka(harian.quantile(0.75), 1))
    r[4].metric("Min – Maks", f"{harian.min()} – {harian.max()}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Distribusi total penjualan harian**")
        fig = px.histogram(x=harian, nbins=25)
        fig.update_traces(
            marker=dict(color=BLUE, line=dict(color="#ffffff", width=2)),
            hovertemplate="%{x} unit: %{y} hari<extra></extra>",
        )
        fig.update_layout(xaxis_title="Unit per hari", yaxis_title="Jumlah hari")
        show(fig)
    with kanan:
        st.markdown("**Sebaran per produk (box plot)**")
        fig = go.Figure()
        for nama in total_produk.index[:8]:
            fig.add_box(y=df[nama], name=nama, marker_color=BLUE)
        fig.update_layout(showlegend=False, yaxis_title="Unit per hari")
        show(fig)
        if len(produk) > 8:
            st.caption("Menampilkan 8 produk terlaris.")

    st.subheader("Korelasi penjualan antarproduk (Pearson)")
    korelasi = df.loc[:, df.std() > 0].corr()
    if korelasi.shape[0] >= 2:
        fig = px.imshow(korelasi, color_continuous_scale=DIVERGING, zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
        fig.update_traces(xgap=2, ygap=2)
        show(fig, max(380, 34 * len(korelasi)))
        st.caption("Biru = cenderung naik bersama, merah = berlawanan, abu-abu = hampir tidak berhubungan.")
    else:
        st.info("Butuh minimal dua produk dengan penjualan yang bervariasi.")

# ---------------------------------------------------------------- Analisis FP-Growth (Metode Utama)
with tab_fp:
    st.subheader(f"FP-Growth dengan Weighted Support — {ws.LABEL_SINGKAT.get(metode_utama, metode_utama)}")
    st.caption(
        "Satu hari dianggap satu transaksi. Hasilnya menunjukkan produk yang sama-sama terjual pada hari yang sama, "
        "bukan pasti dibeli bersama oleh satu pelanggan."
    )

    with st.expander("Parameter aktif & ekspor hasil ke Excel"):
        ep_kiri, ep_kanan = st.columns([3, 1])
        with ep_kiri:
            param_ringkas = pd.DataFrame([
                ("Sumber Data", f"{nama_sumber} (sheet {sheet_terpilih})"),
                ("Jumlah Hari / Produk / Total Unit", f"{len(df)} hari / {len(produk)} produk / {angka(harian.sum())} unit"),
                ("Minimum Support", f"{st.session_state['min_sup_pct']}% ({min_sup:.2f})"),
                ("Minimum Confidence", f"{st.session_state['min_conf_pct']}% ({min_conf:.2f})"),
                ("Metode Utama", ws.LABEL_SINGKAT.get(metode_utama, metode_utama)),
                ("Metode Pembanding", ws.LABEL_SINGKAT.get(metode_pembanding, metode_pembanding)),
            ], columns=["Parameter", "Nilai"])
            st.dataframe(param_ringkas, hide_index=True, width="stretch")
        with ep_kanan:
            st.download_button(
                "📥 Download Hasil (.xlsx)",
                data=excel_bytes,
                file_name=f"ranara_analytics_sup{st.session_state['min_sup_pct']}_conf{st.session_state['min_conf_pct']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )

    bobot = hasil_utama["bobot"]
    with st.expander("Rumus Matematis & Bobot Transaksi yang Digunakan"):
        st.latex(r"WS(X)=\frac{\sum_{t \supseteq X} w(t)}{\sum_{t} w(t)}")
        st.latex(r"WConf(X \to Y)=\frac{WS(X \cup Y)}{WS(X)} \qquad WLift(X \to Y)=\frac{WConf(X \to Y)}{WS(Y)}")
        if metode_utama == ws.TOTAL_UNIT:
            st.latex(r"w(t)=\sum_{i} q_{ti}")
            st.markdown("`q` = jumlah unit produk *i* yang terjual pada hari *t*. Hari dengan volume penjualan total tinggi memiliki bobot transaksi lebih besar.")
        elif metode_utama == ws.BOBOT_ITEM:
            st.latex(r"w(i)=\frac{\sum_t q_{ti}}{\max_j \sum_t q_{tj}} \qquad w(t)=\frac{\sum_{i \in t} w(i)}{|t|}")
            st.markdown("Setiap produk diberi bobot relatif terhadap produk terlaris (`0..1`), lalu bobot hari adalah rata-rata bobot item yang terjual pada hari tersebut.")
            st.dataframe(
                pd.DataFrame({"Total unit": df.sum(), "Bobot item w(i)": ws.bobot_item(df)})
                .sort_values("Bobot item w(i)", ascending=False)
                .rename_axis("Produk"),
                column_config={"Bobot item w(i)": st.column_config.NumberColumn(format="%.4f")},
            )
        else:
            st.latex(r"w(t)=1")
            st.markdown("Seluruh hari pengamatan memiliki bobot seragam sebesar 1 (baseline FP-Growth standar).")

        tabel_bobot = pd.DataFrame({
            "Tanggal": df.index.date,
            "Total unit": harian.values,
            "Bobot w(t)": bobot.values,
        })
        st.dataframe(tabel_bobot, hide_index=True, height=240, width="stretch")
        st.download_button(
            "Unduh bobot harian (CSV)",
            tabel_bobot.to_csv(index=False).encode("utf-8-sig"),
            "bobot_harian.csv",
            "text/csv",
        )

    sub_hasil, sub_visual, sub_tree = st.tabs([
        "Frequent Itemsets & Association Rules",
        "Visualisasi Pola Kombinasi",
        "Struktur FP-Tree",
    ])

    with sub_hasil:
        frequent = hasil_utama["frequent"]
        tabel = hasil_utama["itemset"]
        aturan = hasil_utama["aturan"]

        m_row = st.columns(4)
        m_row[0].metric("Frequent Itemsets", len(tabel))
        m_row[1].metric("Kombinasi (>=2 Produk)", hasil_utama["jumlah_itemset_multi"])
        m_row[2].metric("Association Rules", len(aturan))
        m_row[3].metric("Waktu Komputasi", f"{hasil_utama['waktu_ms']:.2f} ms")

        if not frequent:
            st.warning("Tidak ada frequent itemset yang memenuhi Minimum Support saat ini. Turunkan Minimum Support.")
        else:
            desimal = lambda *kolom: {c: st.column_config.NumberColumn(format="%.4f") for c in kolom}
            st.markdown(f"**Daftar Frequent Itemsets ({len(tabel)})**")
            st.dataframe(
                tabel,
                width="stretch",
                hide_index=True,
                column_config=desimal("Support biasa", "Weighted support", "Selisih"),
            )
            st.download_button(
                "Unduh frequent itemsets (CSV)",
                tabel.to_csv(index=False).encode("utf-8-sig"),
                "frequent_itemset.csv",
                "text/csv",
            )

            if metode_utama != metode_pembanding:
                set_utama = set(frequent.keys())
                set_banding = set(hasil_pembanding["frequent"].keys())
                masuk = sorted(", ".join(sorted(s)) for s in set_utama - set_banding)
                keluar = sorted(", ".join(sorted(s)) for s in set_banding - set_utama)
                st.markdown(
                    f"**Perbandingan Cepat: {ws.LABEL_SINGKAT[metode_utama]} vs {ws.LABEL_SINGKAT[metode_pembanding]}**"
                )
                p = st.columns(3)
                p[0].metric(f"Itemset {ws.LABEL_SINGKAT[metode_pembanding]}", len(set_banding))
                p[1].metric("Hanya lolos di metode utama", len(masuk))
                p[2].metric("Hanya lolos di pembanding", len(keluar))
                if masuk:
                    st.markdown("**Hanya lolos di metode utama:** " + " · ".join(f"`({s})`" for s in masuk))
                if keluar:
                    st.markdown("**Hanya lolos di pembanding:** " + " · ".join(f"`({s})`" for s in keluar))

            if aturan.empty:
                st.info("Tidak ada aturan asosiasi yang memenuhi Minimum Confidence saat ini.")
            else:
                st.markdown(f"**Daftar Association Rules ({len(aturan)})**")
                st.dataframe(
                    aturan,
                    width="stretch",
                    hide_index=True,
                    column_config=desimal(
                        "Support biasa",
                        "Weighted support",
                        "Confidence biasa",
                        "Weighted confidence",
                        "Lift biasa",
                        "Weighted lift",
                    ),
                )
                st.caption(
                    "Weighted Lift > 1 menandakan pasangan produk lebih sering muncul bersama dalam penjualan harian "
                    "dibandingkan ekspektasi independen (tertimbang bobot). Nilai ≈ 1 berarti independen."
                )
                st.download_button(
                    "Unduh aturan asosiasi (CSV)",
                    aturan.to_csv(index=False).encode("utf-8-sig"),
                    "aturan_asosiasi.csv",
                    "text/csv",
                )

            st.markdown("**Penjelasan & Interpretasi Hasil**")
            for baris_penjelasan in buat_penjelasan_aturan(aturan, ws.LABEL_SINGKAT[metode_utama]):
                st.markdown(baris_penjelasan)

    with sub_visual:
        tabel = hasil_utama["itemset"]
        aturan = hasil_utama["aturan"]

        if tabel.empty:
            st.info("Belum ada frequent itemset untuk divisualisasikan. Turunkan Minimum Support.")
        else:
            st.markdown("**1. Jaringan Pola Kombinasi Produk**")
            fig_graf = buat_graf_kombinasi(aturan, tabel, total_produk)
            if fig_graf is not None:
                show(fig_graf, 460)
                st.caption("Garis oranye = Weighted Lift > 1,10; garis biru = hubungan lainnya. Ukuran lingkaran sebanding dengan total penjualan produk.")
            else:
                st.info("Belum ada kombinasi 2 produk atau aturan asosiasi yang terbentuk pada parameter saat ini.")

            vk1, vk2 = st.columns(2)
            with vk1:
                st.markdown("**2. Top Kombinasi (>=2 Produk): Support Biasa vs Weighted Support**")
                multi_top = tabel[tabel["Jumlah produk"] >= 2].head(12)
                if multi_top.empty:
                    st.info("Belum ada frequent itemset dengan minimal 2 produk.")
                else:
                    melted = multi_top.melt(
                        id_vars="Itemset",
                        value_vars=["Support biasa", "Weighted support"],
                        var_name="Metrik",
                        value_name="Nilai",
                    )
                    fig_bar = px.bar(
                        melted,
                        y="Itemset",
                        x="Nilai",
                        color="Metrik",
                        barmode="group",
                        orientation="h",
                        color_discrete_map={"Support biasa": SLATE, "Weighted support": BLUE},
                    )
                    fig_bar.update_layout(
                        yaxis=dict(autorange="reversed"),
                        xaxis_tickformat=".0%",
                        yaxis_title=None,
                        xaxis_title="Support",
                        legend=dict(orientation="h", y=1.12),
                    )
                    show(fig_bar, max(340, 32 * len(multi_top)))

            with vk2:
                st.markdown("**3. Sebaran Support, Confidence, dan Lift Aturan Asosiasi**")
                if aturan.empty:
                    st.info("Belum ada aturan asosiasi untuk diplot.")
                else:
                    fig_sc = px.scatter(
                        aturan,
                        x="Weighted support",
                        y="Weighted confidence",
                        color="Weighted lift",
                        size="Weighted lift",
                        color_continuous_scale=BLUE_SCALE[1:],
                        hover_data=["Aturan", "Support biasa", "Confidence biasa", "Lift biasa"],
                    )
                    fig_sc.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
                    show(fig_sc, 380)

    with sub_tree:
        utama_tree = ws.fp_tree(df, bobot, min_sup)
        items = utama_tree["tabel_header"]["Item"].tolist()[::-1]
        if not items:
            st.warning("FP-Tree kosong. Turunkan Minimum Support.")
        else:
            jenis = st.selectbox(
                "Tree yang ditampilkan",
                ["FP-Tree utama"] + items,
                format_func=lambda x: x if x == "FP-Tree utama" else f"Conditional FP-Tree: {x}",
            )
            item = None if jenis == "FP-Tree utama" else jenis
            pohon = utama_tree if item is None else ws.fp_tree(df, bobot, min_sup, item)

            st.markdown("**Header table** (urutan item dari total bobot terbesar)")
            st.dataframe(
                pohon["tabel_header"],
                hide_index=True,
                width="stretch",
                column_config={"Weighted support": st.column_config.NumberColumn(format="%.4f")},
            )
            if item is None:
                with st.expander("Transaksi dengan item frequent terurut"):
                    st.dataframe(pohon["transaksi"], hide_index=True, width="stretch")
                    st.download_button(
                        "Unduh transaksi terurut (CSV)",
                        pohon["transaksi"].to_csv(index=False).encode("utf-8-sig"),
                        "transaksi_terurut.csv",
                        "text/csv",
                    )
            else:
                st.markdown(f"**Conditional pattern base: {item}**")
                if pohon["basis"].empty:
                    st.info("Item ini selalu berada tepat di bawah akar, sehingga tidak punya jalur prefiks.")
                else:
                    st.dataframe(pohon["basis"], hide_index=True, width="stretch")

            node = ws.daftar_node(pohon["akar"])
            if not node:
                st.info("Conditional FP-Tree kosong: tidak ada item prefiks yang mencapai Minimum Support.")
            else:
                st.markdown("**Gambar tree** (tiap node: produk, jumlah bobot, jumlah hari)")
                dalam = max(d for d, _ in node)
                c1, c2 = st.columns([3, 1])
                maks = dalam
                if dalam > 1:
                    awal = max([d for d in range(1, dalam + 1) if sum(x <= d for x, _ in node) <= 80], default=1)
                    maks = c1.slider(
                        "Kedalaman yang digambar",
                        1,
                        dalam,
                        awal,
                        key=f"dalam-{jenis}-{metode_utama}-{min_sup}-{dalam}",
                    )
                link = c2.checkbox("Tampilkan node-link")
                digambar = sum(d <= maks for d, _ in node)
                st.caption(f"{digambar} dari {len(node)} node digambar.")
                if digambar <= 600:
                    st.graphviz_chart(ws.tree_ke_dot(pohon, maks, link))
                else:
                    st.warning("Terlalu banyak node untuk digambar. Kurangi kedalaman atau naikkan Minimum Support.")
                tn = ws.tabel_node(pohon)
                with st.expander("Tabel seluruh node"):
                    st.dataframe(tn, hide_index=True, width="stretch")
                d1, d2 = st.columns(2)
                d1.download_button(
                    "Unduh node (CSV)",
                    tn.to_csv(index=False).encode("utf-8-sig"),
                    "fp_tree_node.csv",
                    "text/csv",
                )
                d2.download_button("Unduh tree lengkap (.dot)", ws.tree_ke_dot(pohon, dalam, link), "fp_tree.dot")

# ---------------------------------------------------------------- Perbandingan 3 Metode
with tab_banding:
    st.subheader("Perbandingan 3 Metode pada Parameter yang Sama")
    st.caption(
        f"Minimum Support = **{st.session_state['min_sup_pct']}%** · "
        f"Minimum Confidence = **{st.session_state['min_conf_pct']}%** · "
        f"Data: **{len(df)} hari**, **{len(produk)} produk**, **{angka(harian.sum())} unit**."
    )

    ringkasan = perbandingan["ringkasan"]
    hasil_3 = perbandingan["hasil"]
    vs_biasa = perbandingan["vs_biasa"]

    st.markdown("**1. Ringkasan Perbandingan Metrik Ketiga Metode**")
    st.dataframe(
        ringkasan.drop(columns=["Kode metode"]),
        hide_index=True,
        width="stretch",
        column_config={
            "Rata-rata WS/Support": st.column_config.NumberColumn(format="%.4f"),
            "Rata-rata WConf/Conf": st.column_config.NumberColumn(format="%.4f"),
            "Rata-rata WLift/Lift": st.column_config.NumberColumn(format="%.4f"),
            "Waktu komputasi (ms)": st.column_config.NumberColumn(format="%.2f ms"),
        },
    )

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**2. Grafik Perbandingan Jumlah Frequent Itemsets & Association Rules**")
        df_chart = ringkasan.melt(
            id_vars="Metode",
            value_vars=["Frequent itemset", "Kombinasi (>=2 produk)", "Aturan asosiasi"],
            var_name="Kategori",
            value_name="Jumlah",
        )
        fig_cmp = px.bar(
            df_chart,
            x="Metode",
            y="Jumlah",
            color="Kategori",
            barmode="group",
            text="Jumlah",
            color_discrete_map={
                "Frequent itemset": BLUE,
                "Kombinasi (>=2 produk)": GREEN,
                "Aturan asosiasi": ORANGE,
            },
        )
        fig_cmp.update_traces(textposition="outside", cliponaxis=False)
        fig_cmp.update_layout(xaxis_title=None, yaxis_title="Jumlah Pola", legend=dict(orientation="h", y=1.15))
        show(fig_cmp, 380)

    with g2:
        st.markdown("**3. Waktu Komputasi Aktual (Terukur Saat Eksekusi)**")
        fig_time = px.bar(
            ringkasan,
            x="Metode",
            y="Waktu komputasi (ms)",
            text="Waktu komputasi (ms)",
            color="Metode",
            color_discrete_sequence=[SLATE, BLUE, ORANGE],
        )
        fig_time.update_traces(texttemplate="%{text:.2f} ms", textposition="outside", cliponaxis=False, showlegend=False)
        fig_time.update_layout(xaxis_title=None, yaxis_title="Milidetik (ms)")
        show(fig_time, 380)

    st.markdown("**4. Pola Eksklusif: Weighted Support vs FP-Growth Biasa**")
    for metode_ws in [ws.TOTAL_UNIT, ws.BOBOT_ITEM]:
        label_ws = ws.LABEL_SINGKAT[metode_ws]
        diff = vs_biasa[metode_ws]
        with st.container(border=True):
            st.markdown(f"#### {label_ws} dibanding FP-Growth Biasa")
            c_m = st.columns(4)
            c_m[0].metric("Itemset hanya di WS", len(diff["hanya_ws_itemset"]), border=True)
            c_m[1].metric("Itemset hanya di Biasa", len(diff["hanya_biasa_itemset"]), border=True)
            c_m[2].metric("Aturan hanya di WS", len(diff["hanya_ws_aturan"]), border=True)
            c_m[3].metric("Aturan hanya di Biasa", len(diff["hanya_biasa_aturan"]), border=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Itemset yang hanya ditemukan oleh Weighted Support:**")
                if diff["hanya_ws_itemset"]:
                    for p_item in diff["hanya_ws_itemset"]:
                        st.markdown(f"- `{p_item}`")
                else:
                    st.caption("Tidak ada itemset tambahan.")

                st.markdown("**Aturan yang hanya ditemukan oleh Weighted Support:**")
                if diff["hanya_ws_aturan"]:
                    for p_rule in diff["hanya_ws_aturan"]:
                        st.markdown(f"- `{p_rule}`")
                else:
                    st.caption("Tidak ada aturan tambahan.")
            with col_b:
                st.markdown("**Itemset yang hanya ditemukan oleh FP-Growth Biasa:**")
                if diff["hanya_biasa_itemset"]:
                    for p_item in diff["hanya_biasa_itemset"]:
                        st.markdown(f"- `{p_item}`")
                else:
                    st.caption("Tidak ada itemset yang gugur.")

                st.markdown("**Aturan yang hanya ditemukan oleh FP-Growth Biasa:**")
                if diff["hanya_biasa_aturan"]:
                    for p_rule in diff["hanya_biasa_aturan"]:
                        st.markdown(f"- `{p_rule}`")
                else:
                    st.caption("Tidak ada aturan yang gugur.")

    st.markdown("**5. Detail Pola & Aturan Masing-masing Metode**")
    sub_b, sub_tu, sub_iw = st.tabs([
        "FP-Growth Biasa",
        "Weighted Support (Total Unit)",
        "Weighted Support (Item Weight)",
    ])
    desimal_cfg = {
        c: st.column_config.NumberColumn(format="%.4f")
        for c in ["Support biasa", "Weighted support", "Selisih", "Confidence biasa", "Weighted confidence", "Lift biasa", "Weighted lift"]
    }
    for tab_m, kode_m in [(sub_b, ws.BIASA), (sub_tu, ws.TOTAL_UNIT), (sub_iw, ws.BOBOT_ITEM)]:
        with tab_m:
            res_m = hasil_3[kode_m]
            st.markdown(f"**Frequent Itemsets ({res_m['jumlah_itemset']})**")
            st.dataframe(res_m["itemset"], hide_index=True, width="stretch", column_config=desimal_cfg)
            st.markdown(f"**Association Rules ({res_m['jumlah_aturan']})**")
            st.dataframe(res_m["aturan"], hide_index=True, width="stretch", column_config=desimal_cfg)

    st.markdown("**6. Interpretasi Akademis Perbandingan Hasil**")
    n_biasa_i = hasil_3[ws.BIASA]["jumlah_itemset"]
    n_tu_i = hasil_3[ws.TOTAL_UNIT]["jumlah_itemset"]
    n_iw_i = hasil_3[ws.BOBOT_ITEM]["jumlah_itemset"]
    n_biasa_r = hasil_3[ws.BIASA]["jumlah_aturan"]
    n_tu_r = hasil_3[ws.TOTAL_UNIT]["jumlah_aturan"]
    n_iw_r = hasil_3[ws.BOBOT_ITEM]["jumlah_aturan"]

    st.markdown(
        f"""
- **FP-Growth Biasa (Baseline)** menghasilkan **{n_biasa_i} frequent itemset** dan **{n_biasa_r} aturan asosiasi**, karena setiap hari dianggap memiliki bobot sama ($w(t) = 1$) tanpa membedakan hari sepi dan hari ramai.
- **Weighted Support Total Unit** menghasilkan **{n_tu_i} frequent itemset** dan **{n_tu_r} aturan asosiasi** ({len(vs_biasa[ws.TOTAL_UNIT]['hanya_ws_aturan'])} aturan baru yang tidak lolos di FP-Growth biasa, dan {len(vs_biasa[ws.TOTAL_UNIT]['hanya_biasa_aturan'])} aturan yang gugur). Pembobotan ini memberi pengaruh lebih besar pada hari dengan volume penjualan tinggi.
- **Weighted Support Item Weight** menghasilkan **{n_iw_i} frequent itemset** dan **{n_iw_r} aturan asosiasi** ({len(vs_biasa[ws.BOBOT_ITEM]['hanya_ws_aturan'])} aturan baru dan {len(vs_biasa[ws.BOBOT_ITEM]['hanya_biasa_aturan'])} aturan yang gugur). Pembobotan ini menekankan transaksi harian yang memuat produk-produk berpenjualan total tertinggi.
- **Catatan Evaluasi & Metodologi:** Jumlah *frequent itemset* atau aturan yang lebih banyak **tidak otomatis menunjukkan suatu metode lebih unggul**; perbandingan harus mempertimbangkan karakteristik bobot, nilai metrik (*Support/WS*, *Confidence/WConf*, *Lift/WLift*), serta waktu komputasi aktual masing-masing metode. Secara metodologis, seluruh aturan menggambarkan **kombinasi produk yang cenderung muncul bersama dalam penjualan harian yang sama**, bukan kebiasaan pembelian individual pelanggan dalam satu struk.
        """
    )

# ---------------------------------------------------------------- Rekomendasi Bundling
with tab_bundling:
    st.subheader(f"Rekomendasi Paket Bundling Produk ({ws.LABEL_SINGKAT[metode_utama]})")
    st.caption(
        f"Disusun dari kombinasi produk (>= 2 produk) yang lolos Minimum Support {st.session_state['min_sup_pct']}% "
        "dan diurutkan berdasarkan Weighted Lift serta Weighted Confidence. Karena 1 transaksi = 1 hari pengamatan, "
        "daftar ini merupakan kandidat paket promo dari kombinasi produk yang cenderung muncul bersama dalam penjualan harian "
        "(bukan bukti pembelian oleh pelanggan individual yang sama). Ambang Weighted Lift > 1,05 merupakan kriteria operasional aplikasi."
    )

    df_bundling = ws.rekomendasi_bundling(hasil_utama)
    if df_bundling.empty:
        st.warning(
            "Belum ada kombinasi 2 produk atau lebih yang lolos Minimum Support saat ini. "
            "Turunkan Minimum Support untuk memunculkan kandidat paket bundling."
        )
    else:
        bf1, bf2 = st.columns([2, 1])
        pilih_tipe = bf1.radio(
            "Filter ukuran paket bundling",
            ["Semua paket", "Bundling 2 Produk (Duo)", "Bundling 3+ Produk (Combo)"],
            horizontal=True,
        )
        hanya_lift_positif = bf2.checkbox("Hanya tampilkan dengan Lift > 1,0", value=False)

        tampil_bundling = df_bundling.copy()
        if pilih_tipe == "Bundling 2 Produk (Duo)":
            tampil_bundling = tampil_bundling[tampil_bundling["Jumlah produk"] == 2]
        elif pilih_tipe == "Bundling 3+ Produk (Combo)":
            tampil_bundling = tampil_bundling[tampil_bundling["Jumlah produk"] >= 3]
        if hanya_lift_positif:
            tampil_bundling = tampil_bundling[tampil_bundling["Weighted lift"] > 1.0 + 1e-6]

        n_sangat = int((tampil_bundling["Weighted lift"] > 1.05).sum())
        n_duo = int((tampil_bundling["Jumlah produk"] == 2).sum())
        n_combo = int((tampil_bundling["Jumlah produk"] >= 3).sum())

        bm = st.columns(4)
        bm[0].metric("Total Kandidat Bundling", len(tampil_bundling), border=True)
        bm[1].metric("Prioritas Kandidat (Lift > 1,05)", n_sangat, border=True)
        bm[2].metric("Paket Duo (2 Produk)", n_duo, border=True)
        bm[3].metric("Paket Combo (3+ Produk)", n_combo, border=True)

        if tampil_bundling.empty:
            st.info("Tidak ada kandidat bundling yang sesuai dengan filter pilihan Anda.")
        else:
            st.markdown("**Top Rekomendasi Paket Bundling Utama**")
            top_kartu = tampil_bundling.head(6)
            for start_idx in range(0, len(top_kartu), 3):
                cols_k = st.columns(3)
                for offset, (_, r_b) in enumerate(top_kartu.iloc[start_idx : start_idx + 3].iterrows()):
                    with cols_k[offset]:
                        with st.container(border=True):
                            st.markdown(f"**#{start_idx + offset + 1} · {r_b['Paket Bundling']}**")
                            st.caption(f"{r_b['Tipe paket']} · {r_b['Status rekomendasi']}")
                            st.write(
                                f"- **Weighted Support:** `{r_b['Weighted support'] * 100:.2f}%` "
                                f"({r_b['Jumlah hari']} hari / {r_b['Support biasa'] * 100:.2f}% biasa)"
                            )
                            if r_b["Weighted lift"] > 0:
                                st.write(
                                    f"- **Weighted Confidence:** `{r_b['Weighted confidence'] * 100:.2f}%` · "
                                    f"**Weighted Lift:** `{r_b['Weighted lift']:.3f}`"
                                )
                            st.caption(r_b["Alasan bundling"])

            st.markdown("**Grafik Top 12 Kandidat Paket Bundling (Weighted Support & Lift)**")
            top_graf = tampil_bundling.head(12).copy()
            fig_b = px.bar(
                top_graf,
                y="Paket Bundling",
                x="Weighted support",
                color="Weighted lift",
                orientation="h",
                text=top_graf["Weighted support"].map(lambda v: f"{v * 100:.1f}%"),
                color_continuous_scale=BLUE_SCALE[1:],
                hover_data=["Tipe paket", "Jumlah hari", "Aturan terkuat", "Weighted confidence", "Weighted lift"],
            )
            fig_b.update_traces(textposition="outside", cliponaxis=False)
            fig_b.update_layout(
                yaxis=dict(autorange="reversed"),
                yaxis_title=None,
                xaxis_title="Weighted Support",
                xaxis_tickformat=".0%",
            )
            show(fig_b, max(360, 34 * len(top_graf)))

            st.markdown(f"**Tabel Lengkap Rekomendasi Bundling ({len(tampil_bundling)})**")
            st.dataframe(
                tampil_bundling,
                hide_index=True,
                width="stretch",
                column_config={
                    "Support biasa": st.column_config.NumberColumn(format="%.4f"),
                    "Weighted support": st.column_config.NumberColumn(format="%.4f"),
                    "Weighted confidence": st.column_config.NumberColumn(format="%.4f"),
                    "Weighted lift": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.download_button(
                "Unduh rekomendasi bundling (CSV)",
                tampil_bundling.to_csv(index=False).encode("utf-8-sig"),
                "rekomendasi_bundling.csv",
                "text/csv",
            )

# ---------------------------------------------------------------- Data
with tab_data:
    lihat = df.assign(Total=harian).sort_index(ascending=False)
    lihat.index = lihat.index.date
    lihat.index.name = "Tanggal"
    st.dataframe(lihat, width="stretch", height=500)
    dc1, dc2 = st.columns(2)
    dc1.download_button(
        "Unduh data terfilter (CSV)",
        lihat.to_csv().encode("utf-8-sig"),
        "data_penjualan.csv",
        "text/csv",
        width="stretch",
    )
    dc2.download_button(
        "📥 Unduh Data_Harian Standar (.xlsx)",
        ws.ekspor_data_harian_excel(df),
        "data_ranara_bersih.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
