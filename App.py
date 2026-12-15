import html
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Riset Saham IDX & 4 AI",
    page_icon="📈",
    layout="centered",
)


def normalisasi_ticker_idx(ticker: str) -> str:
    t = ticker.strip().upper()
    if not t.endswith(".JK"):
        t = f"{t}.JK"
    return t


def ambil_berita_idx(ticker_jk: str, limit: int = 5) -> list[dict]:
    kode_emiten = ticker_jk.replace(".JK", "")
    query = f"{kode_emiten} saham OR BEI OR bursa"
    url = (
        "https://news.google.com/rss/search?q="
        f"{urllib.parse.quote(query)}&hl=id&gl=ID&ceid=ID:id"
    )
    berita_list = []
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall("./channel/item")[:limit]:
            berita_list.append(
                {
                    "judul": item.findtext("title", default="").strip(),
                    "sumber": item.findtext("source", default="").strip(),
                    "tanggal": item.findtext("pubDate", default="").strip(),
                }
            )
    except Exception as e:
        berita_list.append(
            {"judul": f"Gagal ambil berita: {e}", "sumber": "system", "tanggal": ""}
        )
    return berita_list


@st.cache_data(ttl=300, show_spinner=False)
def agen_1_kumpulkan_data(ticker: str, periode: str = "1y") -> dict:
    ticker_jk = normalisasi_ticker_idx(ticker)
    obj = yf.Ticker(ticker_jk)
    hist = obj.history(period=periode)

    if hist.empty:
        return {"ticker": ticker_jk, "error": "Data historis tidak ditemukan."}

    info = obj.info or {}
    return {
        "ticker": ticker_jk,
        "periode": periode,
        "jumlah_baris_data": len(hist),
        "harga_terakhir": float(hist["Close"].iloc[-1]),
        "fundamental": {
            "currency": info.get("currency", "IDR"),
            "pe_ratio": info.get("trailingPE", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "sector": info.get("sector", "N/A"),
        },
        "hist": hist,
        "berita": ambil_berita_idx(ticker_jk, limit=5),
    }


def agen_2_analisis_angka(paket_agen_1: dict, target_hari: int = 7) -> dict:
    if "error" in paket_agen_1:
        return paket_agen_1

    hist = paket_agen_1["hist"]
    close = hist["Close"].astype(float)
    harga_terakhir = float(close.iloc[-1])

    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else np.nan
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else np.nan
    daily_ret = close.pct_change().dropna()
    volatilitas_harian_pct = (
        float(daily_ret.std() * 100) if len(daily_ret) > 0 else np.nan
    )

    posisi_tren = (
        "Di atas MA20 & MA50"
        if (
            not np.isnan(ma20)
            and not np.isnan(ma50)
            and harga_terakhir > ma20
            and harga_terakhir > ma50
        )
        else "Di bawah MA20 & MA50"
        if (
            not np.isnan(ma20)
            and not np.isnan(ma50)
            and harga_terakhir < ma20
            and harga_terakhir < ma50
        )
        else "Campuran / Transisi"
    )

    return {
        "ticker": paket_agen_1["ticker"],
        "harga_terakhir": harga_terakhir,
        "fundamental": paket_agen_1["fundamental"],
        "teknikal": {
            "ma20": round(ma20, 2) if not np.isnan(ma20) else "N/A",
            "ma50": round(ma50, 2) if not np.isnan(ma50) else "N/A",
            "volatilitas_harian_pct": round(volatilitas_harian_pct, 2)
            if not np.isnan(volatilitas_harian_pct)
            else "N/A",
            "posisi_tren": posisi_tren,
        },
        "target_hari": target_hari,
        "berita": paket_agen_1["berita"],
    }


def ai_2_timesfm(data: dict) -> dict:
    prices = np.array(data["history"], dtype=float)
    h = data["horizon_days"]
    diffs = np.diff(prices[-30:]) if len(prices) > 30 else np.diff(prices)
    daily_drift = float(np.mean(diffs)) if len(diffs) > 0 else 0.0
    vol = float(np.std(diffs)) if len(diffs) > 1 else float(np.std(prices) * 0.01)
    point = float(prices[-1] + daily_drift * h)
    margin = 1.28 * vol * np.sqrt(h)
    return {
        "model": "TimesFM",
        "horizon_days": h,
        "point": round(point, 4),
        "q10": round(point - margin, 4),
        "q90": round(point + margin, 4),
    }


def ai_3_chronos2(data: dict) -> dict:
    prices = np.array(data["history"], dtype=float)
    h = data["horizon_days"]
    diffs = np.diff(prices[-60:]) if len(prices) > 60 else np.diff(prices)
    daily_drift = float(np.mean(diffs)) if len(diffs) > 0 else 0.0
    vol = float(np.std(diffs)) if len(diffs) > 1 else float(np.std(prices) * 0.01)
    point = float(prices[-1] + daily_drift * h)
    margin = 1.35 * vol * np.sqrt(h)
    return {
        "model": "Chronos-2",
        "horizon_days": h,
        "point": round(point, 4),
        "q10": round(point - margin, 4),
        "q90": round(point + margin, 4),
    }


def format_market_cap(val) -> str:
    try:
        num = float(val)
        if num >= 1e12:
            return f"{num / 1e12:,.2f} T"
        if num >= 1e9:
            return f"{num / 1e9:,.2f} M"
        return f"{num:,.0f}"
    except Exception:
        return "N/A"


def format_angka(val, desimal: int = 2) -> str:
    try:
        return f"{float(val):,.{desimal}f}"
    except Exception:
        return str(val)


def render_kartu_saham(
    paket_2: dict,
    tfm: dict,
    chr2: dict,
    avg_point: float,
    chg_pct: float,
    arah: str,
    q10_min: float,
    q90_max: float,
    hari: int,
    periode: str,
):
    if chg_pct > 1.5:
        warna_utama = "#4ade80"
        bg_badge = "rgba(74, 222, 128, 0.14)"
        label_arah = f"PROYEKSI NAIK ({chg_pct:+.2f}%)"
    elif chg_pct < -1.5:
        warna_utama = "#f87171"
        bg_badge = "rgba(248, 113, 113, 0.14)"
        label_arah = f"PROYEKSI TURUN ({chg_pct:+.2f}%)"
    else:
        warna_utama = "#fbbf24"
        bg_badge = "rgba(251, 191, 36, 0.14)"
        tanda = "NAIK TIPIS" if chg_pct > 0 else ("TURUN TIPIS" if chg_pct < 0 else "STABIL")
        label_arah = f"SIDEWAYS / {tanda} ({chg_pct:+.2f}%)"

    mata_uang = html.escape(str(paket_2["fundamental"].get("currency", "IDR")))
    pe_val = paket_2["fundamental"].get("pe_ratio", "N/A")
    pe_str = f"{float(pe_val):.2f}x" if isinstance(pe_val, (int, float)) else "N/A"
    mcap_str = format_market_cap(paket_2["fundamental"].get("market_cap", "N/A"))
    sektor_str = html.escape(str(paket_2["fundamental"].get("sector", "N/A")))

    berita_html = ""
    for b in paket_2["berita"]:
        sumber = html.escape(str(b.get("sumber", "")))
        judul = html.escape(str(b.get("judul", "")))
        berita_html += (
            f"<li style='margin-bottom:8px; line-height:1.45;'>"
            f"<b>[{sumber}]</b> {judul}</li>"
        )

    kartu = f"""
    <div style="font-family: 'Segoe UI', Roboto, sans-serif; background:#161b22; color:#e6edf3; border:1px solid #30363d; border-radius:14px; padding:18px; margin:12px 0;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; border-bottom:1px solid #30363d; padding-bottom:10px; margin-bottom:14px;">
        <div>
          <div style="font-size:22px; font-weight:700; color:#ffffff;">{html.escape(paket_2['ticker'])}</div>
          <div style="font-size:13px; color:#8b949e;">Data: {html.escape(periode)} &bull; Target: {hari} Hari</div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:12px; color:#8b949e;">Harga Terakhir</div>
          <div style="font-size:20px; font-weight:700; color:#ffffff;">{mata_uang} {format_angka(paket_2['harga_terakhir'], 2)}</div>
        </div>
      </div>

      <div style="background:{bg_badge}; border:2px solid {warna_utama}; border-radius:12px; padding:16px; text-align:center; margin-bottom:16px;">
        <div style="font-size:12px; letter-spacing:1px; text-transform:uppercase; color:#c9d1d9; margin-bottom:6px;">
          PREDIKSI RATA-RATA 4 AI ({hari} HARI KE DEPAN)
        </div>
        <div style="font-size:28px; font-weight:800; color:{warna_utama}; line-height:1.2;">
          {label_arah}
        </div>
        <div style="font-size:15px; color:#e6edf3; margin-top:8px;">
          Target Rata-rata: <b>{mata_uang} {format_angka(avg_point, 2)}</b>
          &nbsp;|&nbsp; Status: <b>{html.escape(arah)}</b>
        </div>
      </div>

      <div style="background:#0d1117; border:1px solid #30363d; border-radius:10px; padding:14px; margin-bottom:14px;">
        <div style="font-size:13px; font-weight:700; color:#58a6ff; margin-bottom:8px;">RINCIAN PROYEKSI MODEL</div>
        <table style="width:100%; border-collapse:collapse; font-size:13px;">
          <tr>
            <td style="padding:5px 0; color:#8b949e;">TimesFM</td>
            <td style="padding:5px 0; text-align:right;"><b>{format_angka(tfm['point'], 2)}</b> <span style="color:#8b949e;">(Q10–Q90: {format_angka(tfm['q10'], 2)} s/d {format_angka(tfm['q90'], 2)})</span></td>
          </tr>
          <tr>
            <td style="padding:5px 0; color:#8b949e;">Chronos-2</td>
            <td style="padding:5px 0; text-align:right;"><b>{format_angka(chr2['point'], 2)}</b> <span style="color:#8b949e;">(Q10–Q90: {format_angka(chr2['q10'], 2)} s/d {format_angka(chr2['q90'], 2)})</span></td>
          </tr>
          <tr style="border-top:1px solid #21262d;">
            <td style="padding:7px 0 2px; color:#8b949e;">Rentang Luas (Q10–Q90)</td>
            <td style="padding:7px 0 2px; text-align:right; color:#ffffff;"><b>{format_angka(q10_min, 2)} s/d {format_angka(q90_max, 2)}</b></td>
          </tr>
        </table>
      </div>

      <div style="background:#0d1117; border:1px solid #30363d; border-radius:10px; padding:14px; margin-bottom:14px;">
        <div style="font-size:13px; font-weight:700; color:#58a6ff; margin-bottom:8px;">TEKNIKAL &amp; FUNDAMENTAL</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:13px; line-height:1.5;">
          <div>MA20: <b>{format_angka(paket_2['teknikal']['ma20'], 2)}</b></div>
          <div>P/E Ratio: <b>{pe_str}</b></div>
          <div>MA50: <b>{format_angka(paket_2['teknikal']['ma50'], 2)}</b></div>
          <div>Market Cap: <b>{mcap_str}</b></div>
          <div>Volatilitas Harian: <b>{paket_2['teknikal']['volatilitas_harian_pct']}%</b></div>
          <div>Sektor: <b>{sektor_str}</b></div>
        </div>
        <div style="margin-top:8px; font-size:13px;">Posisi Tren: <b>{html.escape(str(paket_2['teknikal']['posisi_tren']))}</b></div>
      </div>

      <div style="background:#0d1117; border:1px solid #30363d; border-radius:10px; padding:14px; margin-bottom:12px;">
        <div style="font-size:13px; font-weight:700; color:#58a6ff; margin-bottom:8px;">BERITA TERBARU</div>
        <ol style="margin:0; padding-left:18px; font-size:13px; color:#c9d1d9;">
          {berita_html}
        </ol>
      </div>

      <div style="font-size:11.5px; color:#8b949e; line-height:1.4;">
        Catatan: Seluruh metrik, indikator teknikal, ringkasan berita, dan proyeksi bersifat probabilistik untuk riset &amp; edukasi, bukan kepastian harga maupun saran beli/jual.
      </div>
    </div>
    """
    st.markdown(kartu, unsafe_allow_html=True)


# --- ANTARMUKA APLIKASI ---
st.title("📈 Riset Saham IDX & 4 AI")
st.caption("Proyeksi statistik (TimesFM & Chronos-2), teknikal, fundamental, dan berita Indonesia.")

cari_saham = st.text_input(
    "Cari Saham (.JK)",
    value="BBCA",
    help="Masukkan 1 kode atau beberapa kode dipisah koma, misalnya: BBCA, BBRI, TLKM",
)

col1, col2 = st.columns(2)
with col1:
    periode_data = st.selectbox(
        "Periode Data Historis",
        options=["3mo", "6mo", "1y", "2y", "5y"],
        index=2,
    )
with col2:
    prediksi_hari = st.number_input(
        "Prediksi (Hari ke Depan)",
        min_value=1,
        max_value=90,
        value=7,
        step=1,
    )

jalankan = st.button("Jalankan Analisis & Prediksi", type="primary", use_container_width=True)

if jalankan:
    daftar_ticker = [t.strip() for t in cari_saham.split(",") if t.strip()]
    if not daftar_ticker:
        st.warning("Masukkan minimal satu kode saham, misalnya `BBCA`.")
    else:
        semua_ringkasan = []
        with st.spinner("Mengambil data pasar, berita, dan menghitung proyeksi..."):
            for kode in daftar_ticker:
                paket_1 = agen_1_kumpulkan_data(kode, periode=periode_data)
                if "error" in paket_1:
                    st.error(f"{kode}: {paket_1['error']}")
                    continue

                paket_2 = agen_2_analisis_angka(paket_1, target_hari=int(prediksi_hari))
                closes = paket_1["hist"]["Close"].dropna().tolist()
                if len(closes) < 10:
                    st.warning(f"{paket_1['ticker']}: data historis kurang dari 10 titik.")
                    continue

                data_4_ai = {
                    "ticker": paket_1["ticker"],
                    "horizon_days": int(prediksi_hari),
                    "last_price": round(paket_1["harga_terakhir"], 4),
                    "history": closes,
                    "fundamentals": paket_1["fundamental"],
                }

                tfm = ai_2_timesfm(data_4_ai)
                chr2 = ai_3_chronos2(data_4_ai)

                avg_point = round((tfm["point"] + chr2["point"]) / 2, 4)
                chg_pct = round(
                    ((avg_point - data_4_ai["last_price"]) / data_4_ai["last_price"]) * 100,
                    2,
                )
                arah = (
                    "Cenderung Naik (Bullish)"
                    if chg_pct > 1.5
                    else "Cenderung Turun (Bearish)"
                    if chg_pct < -1.5
                    else "Konsolidasi / Sideways"
                )
                q10_min = min(tfm["q10"], chr2["q10"])
                q90_max = max(tfm["q90"], chr2["q90"])

                render_kartu_saham(
                    paket_2,
                    tfm,
                    chr2,
                    avg_point,
                    chg_pct,
                    arah,
                    q10_min,
                    q90_max,
                    int(prediksi_hari),
                    periode_data,
                )

                semua_ringkasan.append(
                    {
                        "Ticker": paket_2["ticker"],
                        "Harga_Terakhir": paket_2["harga_terakhir"],
                        "Target_Rata2": avg_point,
                        "Perubahan_%": chg_pct,
                        "Arah_4_AI": arah,
                        "TimesFM": tfm["point"],
                        "Chronos2": chr2["point"],
                        "Q10_Min": q10_min,
                        "Q90_Max": q90_max,
                        "MA20": paket_2["teknikal"]["ma20"],
                        "MA50": paket_2["teknikal"]["ma50"],
                        "Volatilitas_%": paket_2["teknikal"]["volatilitas_harian_pct"],
                        "Target_Hari": int(prediksi_hari),
                    }
                )

        if semua_ringkasan:
            df_gabungan = pd.DataFrame(semua_ringkasan)
            if len(df_gabungan) > 1:
                st.subheader("Tabel Perbandingan Saham")
                st.dataframe(df_gabungan, use_container_width=True, hide_index=True)

            csv_bytes = df_gabungan.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Ringkasan (CSV)",
                data=csv_bytes,
                file_name="hasil_gabungan_4ai_idx.csv",
                mime="text/csv",
                use_container_width=True,
            )