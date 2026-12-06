"""FP-Growth dengan Weighted Support.

Setiap transaksi (di sini: satu hari) memiliki bobot w(t). Untuk itemset X:

    WS(X) = jumlah w(t) pada transaksi yang memuat X / jumlah w(t) seluruh transaksi

FP-tree menyimpan jumlah bobot (bukan hanya jumlah transaksi) di setiap node.
Karena bobot tidak negatif, WS bersifat anti-monoton sehingga pemangkasan
FP-Growth tetap sah. Jika semua w(t) = 1, hasilnya sama dengan FP-Growth biasa.
"""
from io import BytesIO
from itertools import combinations
import time

import pandas as pd

BIASA = "Tanpa bobot (FP-Growth biasa)"
TOTAL_UNIT = "Bobot hari = total unit terjual"
BOBOT_ITEM = "Bobot item (rata-rata bobot produk per hari)"
METODE = [TOTAL_UNIT, BOBOT_ITEM, BIASA]

LABEL_SINGKAT = {
    BIASA: "FP-Growth Biasa",
    TOTAL_UNIT: "Weighted Support (Total Unit)",
    BOBOT_ITEM: "Weighted Support (Item Weight)",
}

EPS = 1e-9

KOLOM_ITEMSET = [
    "Itemset",
    "Jumlah produk",
    "Jumlah hari",
    "Support biasa",
    "Weighted support",
    "Selisih",
]

KOLOM_ATURAN = [
    "Aturan",
    "Jika terjual",
    "Maka terjual",
    "Support biasa",
    "Weighted support",
    "Confidence biasa",
    "Weighted confidence",
    "Lift biasa",
    "Weighted lift",
]


def bobot_item(qty: pd.DataFrame) -> pd.Series:
    """w(i) = total unit produk i / total unit produk terlaris (0..1)."""
    total = qty.sum()
    maks = total.max()
    return total / maks if maks > 0 else total * 0.0


def bobot_transaksi(qty: pd.DataFrame, metode: str) -> pd.Series:
    """Bobot tiap hari menurut metode yang dipilih."""
    if metode == BIASA:
        return pd.Series(1.0, index=qty.index)
    if metode == TOTAL_UNIT:
        return qty.sum(axis=1).astype(float)
    if metode == BOBOT_ITEM:
        hadir = qty > 0
        jumlah = hadir.astype(float).mul(bobot_item(qty), axis=1).sum(axis=1)
        return (jumlah / hadir.sum(axis=1)).fillna(0.0)
    raise ValueError(f"Metode bobot tidak dikenal: {metode}")


class _Node:
    __slots__ = ("item", "bobot", "hari", "induk", "anak")

    def __init__(self, item, induk):
        self.item = item
        self.bobot = 0.0
        self.hari = 0
        self.induk = induk
        self.anak = {}


def _bangun_tree(transaksi, ambang):
    """transaksi: list (items, bobot, jumlah hari). Kembalikan (akar, header, total bobot per item)."""
    total = {}
    for items, w, _ in transaksi:
        for i in items:
            total[i] = total.get(i, 0.0) + w
    total = {i: w for i, w in total.items() if w >= ambang}
    urutan = {i: n for n, i in enumerate(sorted(total, key=lambda i: (-total[i], i)))}

    akar = _Node(None, None)
    header = {i: [] for i in urutan}
    for items, w, n in transaksi:
        node = akar
        for i in sorted((i for i in items if i in urutan), key=urutan.__getitem__):
            anak = node.anak.get(i)
            if anak is None:
                anak = node.anak[i] = _Node(i, node)
                header[i].append(anak)
            anak.bobot += w
            anak.hari += n
            node = anak
    return akar, header, total


def _pattern_base(nodes):
    """Conditional pattern base: jalur prefiks setiap node suatu item."""
    basis = []
    for node in nodes:
        jalur, induk = [], node.induk
        while induk.item is not None:
            jalur.append(induk.item)
            induk = induk.induk
        if jalur:
            basis.append((jalur[::-1], node.bobot, node.hari))
    return basis


def _tambang(transaksi, ambang, akhiran, hasil):
    _, header, total = _bangun_tree(transaksi, ambang)
    # mulai dari item dengan bobot terkecil (bagian bawah header table)
    for item in reversed(list(header)):
        itemset = akhiran | {item}
        hasil[itemset] = total[item]
        basis = _pattern_base(header[item])
        if basis:
            _tambang(basis, ambang, itemset, hasil)


def _siapkan(qty, bobot, min_ws):
    """Validasi input; kembalikan (daftar transaksi, total bobot)."""
    if not 0 < min_ws <= 1:
        raise ValueError("min_ws harus di antara 0 (eksklusif) dan 1")
    w = bobot.reindex(qty.index).astype(float)
    if w.isna().any() or (w < 0).any():
        raise ValueError("Bobot harus tersedia dan tidak negatif")
    total = float(w.sum())
    if total <= 0:
        return [], 0.0
    kolom = list(qty.columns)
    transaksi = [
        ([kolom[j] for j in baris.nonzero()[0]], float(bw), 1)
        for baris, bw in zip(qty.to_numpy() > 0, w.to_numpy())
        if bw > 0
    ]
    return transaksi, total


def fpgrowth_berbobot(qty: pd.DataFrame, bobot: pd.Series, min_ws: float) -> dict:
    """Cari semua itemset dengan weighted support >= min_ws.

    qty    : baris = transaksi, kolom = produk, nilai = unit (> 0 berarti hadir)
    bobot  : bobot tiap transaksi (tidak negatif)
    Hasil  : {frozenset(produk): weighted support}
    """
    transaksi, total = _siapkan(qty, bobot, min_ws)
    if total <= 0:
        return {}
    hasil = {}
    _tambang(transaksi, min_ws * total - EPS * total, frozenset(), hasil)
    return {k: v / total for k, v in hasil.items()}


def fp_tree(qty: pd.DataFrame, bobot: pd.Series, min_ws: float, item: str = None) -> dict:
    """Bangun FP-tree utama, atau conditional FP-tree jika `item` diisi.

    Hasil: akar (node), total (jumlah bobot seluruh transaksi), header, tabel_header,
    lalu transaksi (item frequent terurut per hari) atau basis (conditional pattern base).
    """
    transaksi, total = _siapkan(qty, bobot, min_ws)
    if total <= 0:
        akar = _Node(None, None)
        tabel_kosong = pd.DataFrame(
            columns=["Urutan", "Item", "Total bobot", "Weighted support", "Jumlah hari", "Jumlah node"]
        )
        hasil = {"akar": akar, "header": {}, "tabel_header": tabel_kosong, "total": 0.0}
        if item is None:
            hasil["transaksi"] = pd.DataFrame(
                columns=["Tanggal", "Produk terjual", "Item frequent terurut", "Bobot w(t)"]
            )
        else:
            hasil["basis"] = pd.DataFrame(columns=["Jalur prefiks", "Bobot", "Jumlah hari"])
        return hasil

    ambang = min_ws * total - EPS * total
    akar, header, jumlah = _bangun_tree(transaksi, ambang)
    basis = []
    if item is not None:
        basis = _pattern_base(header.get(item, []))
        akar, header, jumlah = _bangun_tree(basis, ambang)

    tabel_header = pd.DataFrame(
        [(n + 1, i, jumlah[i], jumlah[i] / total, sum(x.hari for x in nodes), len(nodes))
         for n, (i, nodes) in enumerate(header.items())],
        columns=["Urutan", "Item", "Total bobot", "Weighted support", "Jumlah hari", "Jumlah node"],
    )
    hasil = {"akar": akar, "header": header, "tabel_header": tabel_header, "total": total}
    if item is None:
        urutan = {i: n for n, i in enumerate(header)}
        w_arr = bobot.reindex(qty.index).astype(float).to_numpy()
        baris = []
        for t, row, bw in zip(qty.index, qty.to_numpy() > 0, w_arr):
            produk = [c for c, ada in zip(qty.columns, row) if ada]
            terurut = sorted((c for c in produk if c in urutan), key=urutan.__getitem__)
            baris.append((t.date() if hasattr(t, "date") else t, ", ".join(produk), ", ".join(terurut), float(bw)))
        hasil["transaksi"] = pd.DataFrame(
            baris, columns=["Tanggal", "Produk terjual", "Item frequent terurut", "Bobot w(t)"]
        )
    else:
        hasil["basis"] = pd.DataFrame(
            [(", ".join(j), w, n) for j, w, n in basis], columns=["Jalur prefiks", "Bobot", "Jumlah hari"]
        )
    return hasil


def daftar_node(akar) -> list:
    """Semua node (tanpa akar) sebagai (kedalaman, node), urut depth-first."""
    hasil, tumpukan = [], [(1, n) for n in reversed(list(akar.anak.values()))]
    while tumpukan:
        d, node = tumpukan.pop()
        hasil.append((d, node))
        tumpukan.extend((d + 1, n) for n in reversed(list(node.anak.values())))
    return hasil


def tabel_node(pohon: dict) -> pd.DataFrame:
    total = pohon["total"]
    baris = []
    for d, node in daftar_node(pohon["akar"]):
        jalur, x = [], node
        while x.item is not None:
            jalur.append(x.item)
            x = x.induk
        rasio = (node.bobot / total) if total > 0 else 0.0
        baris.append((" > ".join(jalur[::-1]), node.item, d, node.bobot, rasio, node.hari))
    return pd.DataFrame(baris, columns=["Jalur", "Item", "Kedalaman", "Bobot node", "Bobot / total", "Jumlah hari"])


def tree_ke_dot(pohon: dict, maks_kedalaman: int, node_link: bool = False) -> str:
    """Gambar tree dalam format Graphviz DOT."""
    dot = [
        "digraph FPTree {",
        "rankdir=TB; nodesep=0.25; ranksep=0.45;",
        'node [shape=box, style="rounded,filled", fillcolor="#cde2fb", color="#2a78d6", fontname="Arial", fontsize=11];',
        'edge [color="#898781", arrowsize=0.6];',
        'akar [label="null {}", fillcolor="#f0efec", color="#898781"];',
    ]
    nama = {id(pohon["akar"]): "akar"}
    for d, node in daftar_node(pohon["akar"]):
        if d > maks_kedalaman:
            continue
        nama[id(node)] = f"n{len(nama)}"
        label = str(node.item).replace("\\", "\\\\").replace('"', '\\"')
        dot.append(f'{nama[id(node)]} [label="{label}\\nbobot {node.bobot:.6g}\\n{node.hari} hari"];')
        dot.append(f"{nama[id(node.induk)]} -> {nama[id(node)]};")
    if node_link:
        for nodes in pohon["header"].values():
            tampil = [nama[id(n)] for n in nodes if id(n) in nama]
            dot.extend(
                f'{a} -> {b} [style=dashed, color="#eb6834", constraint=false];' for a, b in zip(tampil, tampil[1:])
            )
    dot.append("}")
    return "\n".join(dot)


def _gabung(s):
    return ", ".join(sorted(s))


def tabel_itemset(qty: pd.DataFrame, hasil: dict) -> pd.DataFrame:
    if not hasil or len(qty) == 0:
        return pd.DataFrame(columns=KOLOM_ITEMSET)
    hadir = qty > 0
    n_total = len(qty)
    baris = []
    for s, ws in hasil.items():
        n = int(hadir[list(s)].all(axis=1).sum())
        sup_biasa = n / n_total
        baris.append((_gabung(s), len(s), n, sup_biasa, ws, ws - sup_biasa))
    return pd.DataFrame(baris, columns=KOLOM_ITEMSET).sort_values(
        ["Weighted support", "Itemset"], ascending=[False, True], ignore_index=True
    )


def tabel_aturan(qty: pd.DataFrame, hasil: dict, min_conf: float) -> pd.DataFrame:
    """Aturan X -> Y dengan weighted confidence = WS(X u Y) / WS(X) dan weighted lift = WConf / WS(Y)."""
    if not hasil or len(qty) == 0:
        return pd.DataFrame(columns=KOLOM_ATURAN)
    hadir = qty > 0
    n_total = len(qty)
    baris = []
    for s, ws in hasil.items():
        if len(s) < 2:
            continue
        for k in range(1, len(s)):
            for kiri in combinations(sorted(s), k):
                x = frozenset(kiri)
                y = s - x
                ws_x = hasil.get(x, 0.0)
                ws_y = hasil.get(y, 0.0)
                if ws_x <= 0 or ws_y <= 0:
                    continue
                conf = ws / ws_x
                if conf < min_conf - EPS:
                    continue
                n_s = int(hadir[list(s)].all(axis=1).sum())
                n_x = int(hadir[list(x)].all(axis=1).sum())
                n_y = int(hadir[list(y)].all(axis=1).sum())
                sup_biasa = n_s / n_total
                conf_biasa = (n_s / n_x) if n_x > 0 else 0.0
                sup_biasa_y = n_y / n_total
                lift_biasa = (conf_biasa / sup_biasa_y) if sup_biasa_y > 0 else 0.0
                teks_x, teks_y = _gabung(x), _gabung(y)
                baris.append((
                    f"{teks_x} -> {teks_y}",
                    teks_x,
                    teks_y,
                    sup_biasa,
                    ws,
                    conf_biasa,
                    conf,
                    lift_biasa,
                    conf / ws_y,
                ))
    if not baris:
        return pd.DataFrame(columns=KOLOM_ATURAN)
    return pd.DataFrame(baris, columns=KOLOM_ATURAN).sort_values(
        ["Weighted lift", "Weighted confidence", "Aturan"], ascending=[False, False, True], ignore_index=True
    )


def _konversi_input_menyamping(raw: pd.DataFrame) -> pd.DataFrame | None:
    """Deteksi sheet format menyamping (seperti Input_Harian: 'Produk / Tanggal') dan ubah ke tabel harian standar."""
    for idx in range(min(5, len(raw))):
        sel_pertama = str(raw.iloc[idx, 0]).strip() if pd.notna(raw.iloc[idx, 0]) else ""
        if sel_pertama.lower().startswith("produk / tanggal"):
            baris_tanggal = raw.iloc[idx, 1:]
            kolom_tgl = pd.to_datetime(baris_tanggal, errors="coerce")
            valid_cols = kolom_tgl[kolom_tgl.notna()].index.tolist()
            if not valid_cols:
                return None

            sub = raw.iloc[idx + 1 :].copy()
            nama_produk = sub.iloc[:, 0].astype(str).str.strip()
            mask_produk = (
                sub.iloc[:, 0].notna()
                & (nama_produk != "")
                & (~nama_produk.str.lower().str.startswith("total terjual"))
            )
            sub = sub.loc[mask_produk]
            if sub.empty:
                return None

            matriks = sub[valid_cols].T
            matriks.columns = nama_produk.loc[mask_produk].tolist()
            matriks.insert(0, "Tanggal", kolom_tgl.loc[valid_cols].values)
            return matriks.reset_index(drop=True)
    return None


def muat_data_excel(source, sheet_name: str = "Data_Harian") -> tuple[pd.DataFrame, dict]:
    """Baca dan validasi dataset penjualan harian dari file Excel tanpa mengubah data asli."""
    excel = pd.ExcelFile(source)
    sheets = excel.sheet_names
    if sheet_name not in sheets:
        raise ValueError(
            f"Sheet '{sheet_name}' tidak ditemukan. Sheet yang tersedia: {', '.join(sheets)}."
        )

    raw = pd.read_excel(excel, sheet_name=sheet_name)
    if raw.empty:
        raise ValueError(f"Sheet '{sheet_name}' kosong dan tidak memiliki data.")

    dikonversi_menyamping = False
    raw.columns = [str(c).strip() for c in raw.columns]
    if "Tanggal" not in raw.columns:
        hasil_konversi = _konversi_input_menyamping(raw)
        if hasil_konversi is None:
            raise ValueError("Kolom 'Tanggal' wajib ada di dalam sheet data penjualan harian.")
        raw = hasil_konversi
        dikonversi_menyamping = True

    kolom_unnamed = [c for c in raw.columns if c.startswith("Unnamed") and raw[c].isna().all()]
    if kolom_unnamed:
        raw = raw.drop(columns=kolom_unnamed)

    tanggal_parsed = pd.to_datetime(raw["Tanggal"], errors="coerce")
    baris_tanggal_invalid = int(tanggal_parsed.isna().sum())
    df = raw.loc[tanggal_parsed.notna()].copy()
    df.index = tanggal_parsed.loc[tanggal_parsed.notna()]
    df.index.name = "Tanggal"
    df = df.drop(columns=["Tanggal"])

    if df.empty:
        raise ValueError("Tidak ada baris dengan format tanggal yang valid pada kolom 'Tanggal'.")

    kolom_produk = []
    kolom_diabaikan = []
    for col in df.columns:
        if str(col).startswith("Unnamed"):
            kolom_diabaikan.append(str(col))
            continue
        numerik = pd.to_numeric(df[col], errors="coerce")
        # Jika kolom sebelumnya bukan kosong total tetapi seluruh nilainya gagal jadi numerik, abaikan kolom non-produk
        non_null_asli = int(df[col].notna().sum())
        non_null_num = int(numerik.notna().sum())
        if non_null_asli > 0 and non_null_num == 0:
            kolom_diabaikan.append(str(col))
            continue
        df[col] = numerik
        kolom_produk.append(col)

    if not kolom_produk:
        raise ValueError("Tidak ditemukan kolom produk numerik yang valid pada file Excel.")

    df = df[kolom_produk]
    if df.columns.duplicated().any():
        duplikat_kolom = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Nama produk duplikat ditemukan: {', '.join(duplikat_kolom)}.")

    baris_kosong_total = int(df.isna().all(axis=1).sum())
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError("Semua baris produk kosong (belum ada angka penjualan).")

    if (df.fillna(0) < 0).any().any():
        kolom_negatif = [c for c in df.columns if (df[c].fillna(0) < 0).any()]
        raise ValueError(
            f"Ditemukan nilai penjualan negatif pada produk: {', '.join(kolom_negatif)}. "
            "Jumlah unit terjual harus >= 0."
        )

    tanggal_duplikat = int(df.index.duplicated().sum())
    nilai_kosong_diisi_nol = int(df.isna().sum().sum())
    df = df.fillna(0).round().astype(int).groupby(level=0).sum().sort_index()

    if int(df.to_numpy().sum()) <= 0:
        raise ValueError("Total penjualan seluruh produk adalah 0 unit. Minimal harus ada 1 unit terjual.")

    info = {
        "sheet": sheet_name,
        "sheets_tersedia": sheets,
        "jumlah_hari": len(df),
        "jumlah_produk": len(df.columns),
        "total_unit": int(df.to_numpy().sum()),
        "hari_tanpa_penjualan": int((df.sum(axis=1) == 0).sum()),
        "baris_tanggal_tidak_valid": baris_tanggal_invalid,
        "baris_kosong_total": baris_kosong_total,
        "tanggal_duplikat": tanggal_duplikat,
        "nilai_kosong_diisi_nol": nilai_kosong_diisi_nol,
        "kolom_diabaikan": kolom_diabaikan,
        "dikonversi_menyamping": dikonversi_menyamping,
    }
    return df, info


def jalankan_eksperimen(qty: pd.DataFrame, min_ws: float, min_conf: float, metode: str) -> dict:
    """Jalankan satu metode FP-Growth (Biasa / Weighted Support) dan ukur waktu komputasi aktual."""
    mulai = time.perf_counter()
    bobot = bobot_transaksi(qty, metode)
    frequent = fpgrowth_berbobot(qty, bobot, min_ws)
    df_itemset = tabel_itemset(qty, frequent)
    df_aturan = tabel_aturan(qty, frequent, min_conf)
    durasi_ms = (time.perf_counter() - mulai) * 1000.0
    return {
        "metode": metode,
        "label": LABEL_SINGKAT.get(metode, metode),
        "bobot": bobot,
        "frequent": frequent,
        "itemset": df_itemset,
        "aturan": df_aturan,
        "jumlah_itemset": len(df_itemset),
        "jumlah_itemset_multi": int((df_itemset["Jumlah produk"] >= 2).sum()) if not df_itemset.empty else 0,
        "jumlah_aturan": len(df_aturan),
        "waktu_ms": durasi_ms,
    }


def bandingkan_tiga_metode(qty: pd.DataFrame, min_ws: float, min_conf: float) -> dict:
    """Bandingkan FP-Growth biasa, Weighted Support Total Unit, dan Item Weight pada parameter identik."""
    hasil_per_metode = {
        metode: jalankan_eksperimen(qty, min_ws, min_conf, metode)
        for metode in [BIASA, TOTAL_UNIT, BOBOT_ITEM]
    }

    baris_ringkas = []
    for metode in [BIASA, TOTAL_UNIT, BOBOT_ITEM]:
        res = hasil_per_metode[metode]
        df_i = res["itemset"]
        df_a = res["aturan"]
        baris_ringkas.append({
            "Metode": res["label"],
            "Kode metode": metode,
            "Frequent itemset": res["jumlah_itemset"],
            "Kombinasi (>=2 produk)": res["jumlah_itemset_multi"],
            "Aturan asosiasi": res["jumlah_aturan"],
            "Rata-rata WS/Support": float(df_i["Weighted support"].mean()) if not df_i.empty else 0.0,
            "Rata-rata WConf/Conf": float(df_a["Weighted confidence"].mean()) if not df_a.empty else 0.0,
            "Rata-rata WLift/Lift": float(df_a["Weighted lift"].mean()) if not df_a.empty else 0.0,
            "Waktu komputasi (ms)": round(res["waktu_ms"], 2),
        })

    ringkasan = pd.DataFrame(baris_ringkas)

    biasa_itemsets = set(hasil_per_metode[BIASA]["frequent"].keys())
    biasa_rules = set(hasil_per_metode[BIASA]["aturan"]["Aturan"].tolist())

    perbandingan_vs_biasa = {}
    for metode in [TOTAL_UNIT, BOBOT_ITEM]:
        res = hasil_per_metode[metode]
        ws_itemsets = set(res["frequent"].keys())
        ws_rules = set(res["aturan"]["Aturan"].tolist())

        hanya_ws_itemset = sorted(_gabung(s) for s in (ws_itemsets - biasa_itemsets))
        hanya_biasa_itemset = sorted(_gabung(s) for s in (biasa_itemsets - ws_itemsets))
        irisan_itemset = sorted(_gabung(s) for s in (ws_itemsets & biasa_itemsets))

        hanya_ws_aturan = sorted(ws_rules - biasa_rules)
        hanya_biasa_aturan = sorted(biasa_rules - ws_rules)
        irisan_aturan = sorted(ws_rules & biasa_rules)

        perbandingan_vs_biasa[metode] = {
            "hanya_ws_itemset": hanya_ws_itemset,
            "hanya_biasa_itemset": hanya_biasa_itemset,
            "irisan_itemset": irisan_itemset,
            "hanya_ws_aturan": hanya_ws_aturan,
            "hanya_biasa_aturan": hanya_biasa_aturan,
            "irisan_aturan": irisan_aturan,
        }

    return {
        "hasil": hasil_per_metode,
        "ringkasan": ringkasan,
        "vs_biasa": perbandingan_vs_biasa,
    }


def rekomendasi_bundling(hasil_eksperimen: dict) -> pd.DataFrame:
    """Susun rekomendasi paket bundling produk dari frequent itemset (>=2 produk) dan aturan asosiasi terkuat."""
    kolom = [
        "Paket Bundling",
        "Jumlah produk",
        "Tipe paket",
        "Jumlah hari",
        "Support biasa",
        "Weighted support",
        "Aturan terkuat",
        "Weighted confidence",
        "Weighted lift",
        "Status rekomendasi",
        "Alasan bundling",
    ]
    df_itemset = hasil_eksperimen["itemset"]
    df_aturan = hasil_eksperimen["aturan"]
    if df_itemset.empty:
        return pd.DataFrame(columns=kolom)

    multi = df_itemset[df_itemset["Jumlah produk"] >= 2].copy()
    if multi.empty:
        return pd.DataFrame(columns=kolom)

    # Petakan setiap itemset (frozenset) ke aturan asosiasi terkuatnya
    aturan_terbaik = {}
    if not df_aturan.empty:
        for _, r in df_aturan.iterrows():
            kiri = [p.strip() for p in str(r["Jika terjual"]).split(",") if p.strip()]
            kanan = [p.strip() for p in str(r["Maka terjual"]).split(",") if p.strip()]
            kunci = frozenset(kiri + kanan)
            kandidat = (float(r["Weighted lift"]), float(r["Weighted confidence"]), str(r["Aturan"]))
            if kunci not in aturan_terbaik or kandidat > aturan_terbaik[kunci]:
                aturan_terbaik[kunci] = kandidat

    baris = []
    for _, row in multi.iterrows():
        produk_list = [p.strip() for p in str(row["Itemset"]).split(",") if p.strip()]
        kunci = frozenset(produk_list)
        n_produk = int(row["Jumlah produk"])
        tipe = f"Bundling {n_produk} Produk"
        paket = " + ".join(produk_list)
        n_hari = int(row["Jumlah hari"])
        sup_b = float(row["Support biasa"])
        ws_val = float(row["Weighted support"])

        if kunci in aturan_terbaik:
            wlift, wconf, teks_aturan = aturan_terbaik[kunci]
        else:
            wlift, wconf, teks_aturan = 0.0, 0.0, "Belum lolos min. confidence"

        if wlift > 1.05 and wconf > 0:
            status = "Prioritas Kandidat Bundling (Lift > 1,05)"
            alasan = (
                f"Kemunculan bersama dalam penjualan harian lebih tinggi dari ekspektasi independen "
                f"(WLift {wlift:.3f}, WConf {wconf * 100:.1f}%)."
            )
            prioritas = 3
        elif wlift > 1.0 + EPS and wconf > 0:
            status = "Kandidat dengan Asosiasi Positif"
            alasan = (
                f"Asosiasi penjualan harian positif (WLift {wlift:.3f}, WConf {wconf * 100:.1f}%) "
                f"pada {n_hari} hari pengamatan."
            )
            prioritas = 2
        else:
            status = "Kombinasi Produk yang Sering Terjual"
            alasan = (
                f"Sama-sama terjual pada {n_hari} hari pengamatan (WS {ws_val * 100:.1f}%) "
                "karena sama-sama merupakan produk populer."
            )
            prioritas = 1

        baris.append((
            paket,
            n_produk,
            tipe,
            n_hari,
            sup_b,
            ws_val,
            teks_aturan,
            wconf,
            wlift,
            status,
            alasan,
            prioritas,
        ))

    df_out = pd.DataFrame(baris, columns=kolom + ["_prioritas"]).sort_values(
        ["_prioritas", "Weighted lift", "Weighted support", "Jumlah produk"],
        ascending=[False, False, False, True],
        ignore_index=True,
    )
    return df_out.drop(columns=["_prioritas"])


def ekspor_data_harian_excel(qty: pd.DataFrame) -> bytes:
    """Ekspor tabel Data_Harian bersih (standar Tanggal x Produk) ke Excel (.xlsx)."""
    buffer = BytesIO()
    df_out = qty.copy()
    df_out.insert(0, "Tanggal", df_out.index.date)
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_out.to_excel(writer, sheet_name="Data_Harian", index=False)
        ws_sheet = writer.sheets["Data_Harian"]
        for col in ws_sheet.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=10)
            ws_sheet.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 40)
    return buffer.getvalue()


def ekspor_hasil_excel(
    qty: pd.DataFrame,
    min_ws: float,
    min_conf: float,
    metode_utama: str,
    metode_pembanding: str,
    perbandingan: dict,
) -> bytes:
    """Ekspor hasil analisis lengkap (parameter, perbandingan 3 metode, itemset, aturan, bobot) ke Excel (.xlsx)."""
    buffer = BytesIO()
    hasil = perbandingan["hasil"]
    vs_biasa = perbandingan["vs_biasa"]

    df_param = pd.DataFrame([
        ("Minimum Support (%)", f"{min_ws * 100:.0f}% ({min_ws:.2f})"),
        ("Minimum Confidence (%)", f"{min_conf * 100:.0f}% ({min_conf:.2f})"),
        ("Metode Utama", LABEL_SINGKAT.get(metode_utama, metode_utama)),
        ("Metode Pembanding", LABEL_SINGKAT.get(metode_pembanding, metode_pembanding)),
        ("Rentang Tanggal", f"{qty.index.min():%d/%m/%Y} - {qty.index.max():%d/%m/%Y}"),
        ("Jumlah Transaksi (Hari)", len(qty)),
        ("Jumlah Produk Dianalisis", len(qty.columns)),
        ("Total Penjualan (Unit)", int(qty.to_numpy().sum())),
    ], columns=["Parameter", "Nilai"])

    bobot_harian = pd.DataFrame({
        "Tanggal": qty.index.date,
        "Total unit terjual": qty.sum(axis=1).values,
        "Bobot FP-Growth Biasa": hasil[BIASA]["bobot"].values,
        "Bobot Total Unit": hasil[TOTAL_UNIT]["bobot"].values,
        "Bobot Item Weight": hasil[BOBOT_ITEM]["bobot"].values,
    })

    baris_selisih = []
    for metode in [TOTAL_UNIT, BOBOT_ITEM]:
        label = LABEL_SINGKAT[metode]
        diff = vs_biasa[metode]
        for pola in diff["hanya_ws_itemset"]:
            baris_selisih.append((label, "Itemset", "Hanya ditemukan Weighted Support", pola))
        for pola in diff["hanya_biasa_itemset"]:
            baris_selisih.append((label, "Itemset", "Hanya ditemukan FP-Growth Biasa", pola))
        for pola in diff["hanya_ws_aturan"]:
            baris_selisih.append((label, "Aturan Asosiasi", "Hanya ditemukan Weighted Support", pola))
        for pola in diff["hanya_biasa_aturan"]:
            baris_selisih.append((label, "Aturan Asosiasi", "Hanya ditemukan FP-Growth Biasa", pola))
    df_selisih = pd.DataFrame(
        baris_selisih,
        columns=["Metode Weighted Support", "Jenis Pola", "Kategori Perbedaan", "Pola"],
    )

    df_bundling = rekomendasi_bundling(hasil[metode_utama])

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_param.to_excel(writer, sheet_name="Parameter_Eksperimen", index=False)
        perbandingan["ringkasan"].to_excel(writer, sheet_name="Ringkasan_3_Metode", index=False)
        df_bundling.to_excel(writer, sheet_name="Rekomendasi_Bundling", index=False)
        hasil[TOTAL_UNIT]["itemset"].to_excel(writer, sheet_name="Itemset_Total_Unit", index=False)
        hasil[TOTAL_UNIT]["aturan"].to_excel(writer, sheet_name="Aturan_Total_Unit", index=False)
        hasil[BOBOT_ITEM]["itemset"].to_excel(writer, sheet_name="Itemset_Item_Weight", index=False)
        hasil[BOBOT_ITEM]["aturan"].to_excel(writer, sheet_name="Aturan_Item_Weight", index=False)
        hasil[BIASA]["itemset"].to_excel(writer, sheet_name="Itemset_FPGrowth_Biasa", index=False)
        hasil[BIASA]["aturan"].to_excel(writer, sheet_name="Aturan_FPGrowth_Biasa", index=False)
        df_selisih.to_excel(writer, sheet_name="Perbedaan_Pola", index=False)
        bobot_harian.to_excel(writer, sheet_name="Bobot_Harian", index=False)

        for ws_sheet in writer.sheets.values():
            for col in ws_sheet.columns:
                max_len = max((len(str(cell.value or "")) for cell in col), default=10)
                ws_sheet.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 60)

    return buffer.getvalue()
