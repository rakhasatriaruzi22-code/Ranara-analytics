"""Uji FP-Growth berbobot terhadap perhitungan brute force, aturan asosiasi, validasi Excel, dan perbandingan 3 metode.

Jalankan: python test_fpgrowth_ws.py
"""
from io import BytesIO
from itertools import combinations
import tracemalloc

import numpy as np
import pandas as pd

import fpgrowth_ws as ws


def data_asli():
    df, _ = ws.muat_data_excel("data/data_ranara_bersih.xlsx", sheet_name="Data_Harian")
    return df


def brute(qty, bobot, min_ws):
    hadir, w, kol = qty.to_numpy() > 0, bobot.to_numpy(float), list(qty.columns)
    total, hasil = w.sum(), {}
    for k in range(1, len(kol) + 1):
        for s in combinations(range(len(kol)), k):
            v = w[hadir[:, s].all(axis=1)].sum() / total
            if v >= min_ws - 1e-9:
                hasil[frozenset(kol[j] for j in s)] = v
    return hasil


def brute_rules(qty, frequent, min_conf):
    hadir = qty > 0
    n_total = len(qty)
    aturan = {}
    for s, ws_s in frequent.items():
        if len(s) < 2:
            continue
        for k in range(1, len(s)):
            for kiri in combinations(sorted(s), k):
                x = frozenset(kiri)
                y = s - x
                wconf = ws_s / frequent[x]
                if wconf >= min_conf - 1e-9:
                    wlift = wconf / frequent[y]
                    n_s = int(hadir[list(s)].all(axis=1).sum())
                    n_x = int(hadir[list(x)].all(axis=1).sum())
                    n_y = int(hadir[list(y)].all(axis=1).sum())
                    conf_biasa = n_s / n_x
                    lift_biasa = conf_biasa / (n_y / n_total)
                    key = (", ".join(sorted(x)), ", ".join(sorted(y)))
                    aturan[key] = (ws_s, wconf, wlift, conf_biasa, lift_biasa)
    return aturan


def cocokkan(qty, min_ws):
    for metode in ws.METODE:
        bobot = ws.bobot_transaksi(qty, metode)
        a, b = ws.fpgrowth_berbobot(qty, bobot, min_ws), brute(qty, bobot, min_ws)
        assert a.keys() == b.keys(), (metode, min_ws, a.keys() ^ b.keys())
        assert all(abs(a[k] - b[k]) < 1e-9 for k in a), metode


def test_contoh_manual():
    qty = pd.DataFrame({"A": [2, 1, 0], "B": [1, 0, 3]})
    # Total Unit: w = [3, 1, 3], sum = 7
    h = ws.fpgrowth_berbobot(qty, ws.bobot_transaksi(qty, ws.TOTAL_UNIT), 0.1)
    assert abs(h[frozenset("A")] - 4 / 7) < 1e-9
    assert abs(h[frozenset("B")] - 6 / 7) < 1e-9
    assert abs(h[frozenset("AB")] - 3 / 7) < 1e-9
    r = ws.tabel_aturan(qty, h, 0.0).set_index("Jika terjual")
    assert abs(r.loc["A", "Weighted confidence"] - 0.75) < 1e-9
    assert abs(r.loc["A", "Weighted lift"] - 0.875) < 1e-9
    # Cek metrik biasa: sup_biasa(A)=2/3, sup_biasa(B)=2/3, sup_biasa(AB)=1/3 -> conf_biasa(A->B)=0.5, lift_biasa=0.75
    assert abs(r.loc["A", "Confidence biasa"] - 0.5) < 1e-9
    assert abs(r.loc["A", "Lift biasa"] - 0.75) < 1e-9

    # Item Weight: total(A)=3, total(B)=4 -> w_item(A)=0.75, w_item(B)=1.0
    # hari 0 (A,B): (0.75+1)/2 = 0.875; hari 1 (A): 0.75; hari 2 (B): 1.0 -> sum = 2.625
    wi = ws.bobot_transaksi(qty, ws.BOBOT_ITEM)
    assert abs(wi.iloc[0] - 0.875) < 1e-9
    assert abs(wi.iloc[1] - 0.75) < 1e-9
    assert abs(wi.iloc[2] - 1.0) < 1e-9
    h_iw = ws.fpgrowth_berbobot(qty, wi, 0.1)
    assert abs(h_iw[frozenset("A")] - (0.875 + 0.75) / 2.625) < 1e-9
    assert abs(h_iw[frozenset("AB")] - 0.875 / 2.625) < 1e-9


def test_data_acak():
    rng = np.random.default_rng(1)
    for _ in range(40):
        n, m = rng.integers(3, 30), rng.integers(2, 7)
        qty = pd.DataFrame(rng.integers(0, 4, (n, m)), columns=list("ABCDEF")[:m])
        if qty.to_numpy().sum() == 0:
            continue
        for min_ws in (0.01, 0.05, 0.10, 0.25, 0.50, 1.00):
            cocokkan(qty, min_ws)


def test_data_asli_dan_aturan():
    qty = data_asli()
    assert qty.shape == (572, 17)
    assert int(qty.to_numpy().sum()) == 8776

    for min_ws, min_conf in ((0.10, 0.60), (0.05, 0.50), (0.20, 0.60), (0.25, 0.70)):
        cocokkan(qty, min_ws)
        for metode in ws.METODE:
            bobot = ws.bobot_transaksi(qty, metode)
            freq = ws.fpgrowth_berbobot(qty, bobot, min_ws)
            df_aturan = ws.tabel_aturan(qty, freq, min_conf)
            ref = brute_rules(qty, freq, min_conf)
            assert len(df_aturan) == len(ref), (metode, min_ws, min_conf)
            for _, row in df_aturan.iterrows():
                k = (row["Jika terjual"], row["Maka terjual"])
                ws_s, wconf, wlift, conf_b, lift_b = ref[k]
                assert abs(row["Weighted support"] - ws_s) < 1e-9
                assert abs(row["Weighted confidence"] - wconf) < 1e-9
                assert abs(row["Weighted lift"] - wlift) < 1e-9
                assert abs(row["Confidence biasa"] - conf_b) < 1e-9
                assert abs(row["Lift biasa"] - lift_b) < 1e-9


def test_fp_tree():
    qty = pd.DataFrame({"A": [2, 1, 0], "B": [1, 0, 3]})
    p = ws.fp_tree(qty, ws.bobot_transaksi(qty, ws.TOTAL_UNIT), 0.1)  # w = 3, 1, 3; urutan B (6), A (4)
    n = ws.tabel_node(p).set_index("Jalur")
    assert n["Bobot node"].to_dict() == {"B": 6, "B > A": 3, "A": 1}
    assert n["Jumlah hari"].to_dict() == {"B": 2, "B > A": 1, "A": 1}
    c = ws.fp_tree(qty, ws.bobot_transaksi(qty, ws.TOTAL_UNIT), 0.1, "A")
    assert ws.tabel_node(c)["Jalur"].tolist() == ["B"]
    assert c["basis"]["Bobot"].tolist() == [3]
    assert ws.tree_ke_dot(p, 9, True).count("->") == 4  # 3 sisi + 1 node-link

    qty = data_asli()
    for metode in ws.METODE:
        p = ws.fp_tree(qty, ws.bobot_transaksi(qty, metode), 0.02)
        per_item = ws.tabel_node(p).groupby("Item")["Bobot node"].sum()
        for _, r in p["tabel_header"].iterrows():
            assert abs(per_item[r["Item"]] - r["Total bobot"]) < 1e-6


def test_perbandingan_dan_ekspor_excel():
    qty = data_asli()
    assert "Chocolate" in qty.columns and "Mochaccino" in qty.columns
    cmp = ws.bandingkan_tiga_metode(qty, 0.10, 0.60)
    assert len(cmp["ringkasan"]) == 3

    bundling = ws.rekomendasi_bundling(cmp["hasil"][ws.TOTAL_UNIT])
    assert not bundling.empty
    assert set(bundling["Jumlah produk"]) >= {2}

    xlsx_bytes = ws.ekspor_hasil_excel(qty, 0.10, 0.60, ws.TOTAL_UNIT, ws.BIASA, cmp)
    wb = pd.ExcelFile(BytesIO(xlsx_bytes))
    expected_sheets = {
        "Parameter_Eksperimen",
        "Ringkasan_3_Metode",
        "Rekomendasi_Bundling",
        "Itemset_Total_Unit",
        "Aturan_Total_Unit",
        "Itemset_Item_Weight",
        "Aturan_Item_Weight",
        "Itemset_FPGrowth_Biasa",
        "Aturan_FPGrowth_Biasa",
        "Perbedaan_Pola",
        "Bobot_Harian",
    }
    assert expected_sheets.issubset(set(wb.sheet_names))

    # Uji muat sheet menyamping (Input_Harian) & data_ranara_bersih.xlsx
    df_ih, info_ih = ws.muat_data_excel("data/data_ranara.xlsx", sheet_name="Input_Harian")
    assert info_ih["dikonversi_menyamping"] is True
    assert df_ih.shape == (482, 17)
    assert list(df_ih.columns) == list(qty.columns)

    df_bersih, info_bersih = ws.muat_data_excel("data/data_ranara_bersih.xlsx", sheet_name="Data_Harian")
    assert info_bersih["dikonversi_menyamping"] is False
    assert df_bersih.equals(qty)


def test_validasi_excel():
    # Sheet tidak ditemukan
    buf = BytesIO()
    pd.DataFrame({"Tanggal": ["2026-01-01"], "Kopi": [5]}).to_excel(buf, sheet_name="Lain", index=False)
    buf.seek(0)
    try:
        ws.muat_data_excel(buf, sheet_name="Data_Harian")
        assert False, "Seharusnya gagal karena sheet tidak ada"
    except ValueError as e:
        assert "Data_Harian" in str(e)

    # Nilai negatif ditolak
    buf2 = BytesIO()
    pd.DataFrame({"Tanggal": ["2026-01-01"], "Kopi": [-2]}).to_excel(buf2, sheet_name="Data_Harian", index=False)
    buf2.seek(0)
    try:
        ws.muat_data_excel(buf2, sheet_name="Data_Harian")
        assert False, "Seharusnya gagal karena nilai negatif"
    except ValueError as e:
        assert "negatif" in str(e).lower()

    # Unggah format valid sukses
    buf3 = BytesIO()
    pd.DataFrame({
        "Tanggal": ["2026-01-01", "2026-01-02"],
        "Sanger": [3, 1],
        "Americano": [2, 0],
    }).to_excel(buf3, sheet_name="Data_Harian", index=False)
    buf3.seek(0)
    df_ok, info_ok = ws.muat_data_excel(buf3, sheet_name="Data_Harian")
    assert df_ok.shape == (2, 2)
    assert info_ok["total_unit"] == 6


if __name__ == "__main__":
    for nama, f in list(globals().items()):
        if nama.startswith("test_"):
            f()
            print("OK", nama)

    qty = data_asli()
    print("\n=== HASIL PENGUJIAN PADA PARAMETER MIN_SUP = 10%, MIN_CONF = 60% ===")
    for metode in ws.METODE:
        tracemalloc.start()
        res = ws.jalankan_eksperimen(qty, 0.10, 0.60, metode)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"\n## {ws.LABEL_SINGKAT[metode]} | itemset={res['jumlah_itemset']} | "
            f"aturan={res['jumlah_aturan']} | waktu={res['waktu_ms']:.2f} ms | peak_mem={peak / 1024:.1f} KB"
        )
        print(res["itemset"].head(5).to_string(index=False))
        print(res["aturan"].head(5).to_string(index=False))

    cmp = ws.bandingkan_tiga_metode(qty, 0.10, 0.60)
    print("\n=== RINGKASAN PERBANDINGAN 3 METODE (10% / 60%) ===")
    print(cmp["ringkasan"].drop(columns=["Kode metode"]).to_string(index=False))
    for m in (ws.TOTAL_UNIT, ws.BOBOT_ITEM):
        d = cmp["vs_biasa"][m]
        print(
            f"\n{ws.LABEL_SINGKAT[m]} vs FP-Growth Biasa -> "
            f"itemset hanya WS: {len(d['hanya_ws_itemset'])}, hanya Biasa: {len(d['hanya_biasa_itemset'])}, "
            f"aturan hanya WS: {len(d['hanya_ws_aturan'])}, hanya Biasa: {len(d['hanya_biasa_aturan'])}"
        )
    print("\n=== TOP 8 REKOMENDASI PAKET BUNDLING (TOTAL UNIT, 10% / 60%) ===")
    print(ws.rekomendasi_bundling(cmp["hasil"][ws.TOTAL_UNIT]).head(8)[
        ["Paket Bundling", "Tipe paket", "Jumlah hari", "Weighted support", "Weighted confidence", "Weighted lift", "Status rekomendasi"]
    ].to_string(index=False))
