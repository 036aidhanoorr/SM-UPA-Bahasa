import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler
import streamlit as st
from style import apply_custom_theme, preprocess_toefl_data

st.set_page_config(
    page_title="Klasterisasi TOEFL Mahasiswa POLNES",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = [
    {"id": "home", "label": "Beranda", "bg": "#FAFDFB"},
    {"id": "business", "label": "Business Understanding", "bg": "#FAFDFB"},
    {"id": "acquisition", "label": "Data Acquisition", "bg": "#FAFDFB"},
    {"id": "understanding", "label": "Data Understanding", "bg": "#FAFDFB"},
    {"id": "preparation", "label": "Data Preparation", "bg": "#FAFDFB"},
    {"id": "eda", "label": "EDA", "bg": "#FAFDFB"},
    {"id": "evaluasi", "label": "Evaluasi Model", "bg": "#FAFDFB"},
    {"id": "clustering", "label": "Clustering", "bg": "#FAFDFB"},
    {"id": "interpretasi", "label": "Interpretasi Hasil", "bg": "#FAFDFB"},
]

if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "home"

if "uploaded_file_cache" not in st.session_state:
    st.session_state["uploaded_file_cache"] = None

apply_custom_theme("#FAFDFB")

st.markdown(
    """
    <style>
    @media (prefers-color-scheme: dark) {
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #FAFDFB !important;
            color: #0A3D2E !important;
        }

        div[data-testid="stHorizontalBlock"] button[kind="secondary"],
        div[data-testid="stHorizontalBlock"] button[kind="secondary"] p {
            background-color: #1F2937 !important;
            color: #FFFFFF !important;
            border: 1px solid #374151 !important;
        }

        div[data-testid="stHorizontalBlock"] button[kind="primary"],
        div[data-testid="stHorizontalBlock"] button[kind="primary"] p {
            color: #FFFFFF !important;
        }

        div[data-baseweb="select"] > div {
            background-color: #1F2937 !important;
            color: #FFFFFF !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] svg {
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }

        [data-testid="stAppViewContainer"] > .main h1,
        [data-testid="stAppViewContainer"] > .main h2,
        [data-testid="stAppViewContainer"] > .main h3,
        [data-testid="stAppViewContainer"] > .main h4,
        [data-testid="stAppViewContainer"] > .main > div > div > div > [data-testid="stMarkdownContainer"] > p,
        [data-testid="stAppViewContainer"] > .main > div > div > div > [data-testid="stMarkdownContainer"] > ul li,
        [data-testid="stAppViewContainer"] > .main > div > div > div > [data-testid="stMarkdownContainer"] > ol li,
        .paper-card, .paper-card p, .paper-card li, .paper-card h4,
        .paper-card-accent, .paper-card-accent p, .paper-card-accent li, .paper-card-accent h4,
        label[data-testid="stWidgetLabel"] p,
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"] div {
            color: #0A3D2E !important;
        }

        [data-testid="stMetricDelta"],
        [data-testid="stMetricDelta"] *,
        code,
        [data-testid="stAlert"],
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div {
            color: #FFFFFF !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_file_bytes(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    bio = io.BytesIO(file_bytes)
    if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(bio)
    return pd.read_csv(bio)


def load_toefl_data(uploaded_file) -> pd.DataFrame:
    try:
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        return read_file_bytes(file_bytes, uploaded_file.name)
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        return pd.DataFrame()


@st.cache_data
def get_clean_data(df_raw: pd.DataFrame):
    return preprocess_toefl_data(df_raw)


def susun_kolom_tampil(
    df: pd.DataFrame, kolom_identitas: list, kolom_fitur: list, extra_cols: list = None
) -> list:
    cols = []
    for c in kolom_identitas:
        if c in df.columns and c not in cols:
            cols.append(c)
    for c in ["Prodi", "Section 1", "Section 2", "Section 3", "Total"]:
        if c in df.columns and c not in cols:
            cols.append(c)
    for c in kolom_fitur:
        if c in df.columns and c not in cols:
            cols.append(c)
    if extra_cols:
        for c in extra_cols:
            if c in df.columns and c not in cols:
                cols.append(c)
    return cols


def urutkan_label_berdasarkan_skor(
    X_scaled: np.ndarray, labels: np.ndarray, k_val: int
) -> np.ndarray:
    mean_scores = {}
    for c_idx in range(k_val):
        mask = labels == c_idx
        mean_scores[c_idx] = (
            float(np.mean(X_scaled[mask])) if np.any(mask) else float("inf")
        )

    sorted_clusters = sorted(mean_scores.keys(), key=lambda c: mean_scores[c])
    remap = {old_c: new_c for new_c, old_c in enumerate(sorted_clusters)}
    return np.array([remap[lbl] for lbl in labels])


@st.cache_data
def hitung_evaluasi_full(
    _X_scaled_tuple, optimal_k: int, k_min_range: int = 1, k_max_range: int = 7
):
    X_scaled = np.array(_X_scaled_tuple)

    inertia = []
    K_range = list(range(k_min_range, k_max_range + 1))
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertia.append(km.inertia_)

    k_prev = max(2, optimal_k - 1)
    k_next = min(k_max_range, optimal_k + 1)
    perbandingan_k = sorted(list(set([k_prev, optimal_k, k_next])))

    tabel_hasil_eval = []
    sil_scores_dict = {}

    for k_val in perbandingan_k:
        km_test = KMeans(n_clusters=k_val, random_state=42, n_init=10)
        raw_labels = km_test.fit_predict(X_scaled)
        labels_test = urutkan_label_berdasarkan_skor(X_scaled, raw_labels, k_val)
        score_test = silhouette_score(X_scaled, labels_test)
        vals_test = silhouette_samples(X_scaled, labels_test)

        sil_scores_dict[k_val] = {
            "labels": labels_test,
            "score": score_test,
            "vals": vals_test,
        }

        if k_val == optimal_k:
            ket = "Titik Optimal (Elbow)"
        elif k_val < optimal_k:
            ket = "Kandidat Pembanding (Sebelum Optimal)"
        else:
            ket = "Kandidat Pembanding (Sesudah Optimal)"

        tabel_hasil_eval.append({
            "Jumlah Klaster (K)": f"K = {k_val}",
            "Rata-Rata Silhouette Score": round(score_test, 4),
            "Keterangan": ket,
        })

    return (
        inertia,
        K_range,
        perbandingan_k,
        sil_scores_dict,
        pd.DataFrame(tabel_hasil_eval),
    )


def find_optimal_k(k_list, inertia_list):
    p1 = np.array([k_list[0], inertia_list[0]])
    p2 = np.array([k_list[-1], inertia_list[-1]])

    distances = []
    for k, val in zip(k_list, inertia_list):
        p0 = np.array([k, val])
        n = np.abs(
            (p2[1] - p1[1]) * p0[0]
            - (p2[0] - p1[0]) * p0[1]
            + p2[0] * p1[1]
            - p2[1] * p1[0]
        )
        d = np.sqrt((p2[1] - p1[1]) ** 2 + (p2[0] - p1[0]) ** 2)
        dist = n / d if d != 0 else 0
        distances.append(dist)

    return k_list[np.argmax(distances)]


@st.cache_data
def jalankan_clustering_cached(df_clean: pd.DataFrame, kolom_fitur: list):
    df_out = df_clean.copy()
    X = df_out[kolom_fitur]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=1)
    df_out["PC1"] = pca.fit_transform(X_scaled)
    explained_variance = pca.explained_variance_ratio_[0] * 100

    inertia = []
    K_range = list(range(1, 8))
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertia.append(km.inertia_)

    optimal_k = find_optimal_k(K_range, inertia)

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    raw_clusters = kmeans.fit_predict(X_scaled)

    mean_scores = {
        c_idx: (
            float(np.mean(X_scaled[raw_clusters == c_idx]))
            if np.any(raw_clusters == c_idx)
            else float("inf")
        )
        for c_idx in range(optimal_k)
    }
    sorted_clusters = sorted(mean_scores.keys(), key=lambda c: mean_scores[c])
    remap = {old_c: new_c for new_c, old_c in enumerate(sorted_clusters)}

    df_out["Klaster"] = np.array([remap[lbl] for lbl in raw_clusters])
    df_out["Tier_Rank"] = df_out["Klaster"] + 1
    df_out["Level_Tier"] = df_out["Tier_Rank"].apply(lambda x: f"Tier {x}")

    centers_scaled_sorted = kmeans.cluster_centers_[sorted_clusters]
    centers_original = scaler.inverse_transform(centers_scaled_sorted)

    centroid_rows = []
    for idx_t in range(optimal_k):
        t_label = f"Tier {idx_t + 1}"
        jml_mhs = int((df_out["Level_Tier"] == t_label).sum())
        row_data = {
            "Tier": t_label,
            "Jumlah Mahasiswa": jml_mhs,
        }
        for j, col_name in enumerate(kolom_fitur):
            row_data[f"Centroid {col_name}"] = round(
                float(centers_original[idx_t, j]), 2
            )
        for j, col_name in enumerate(kolom_fitur):
            row_data[f"Z-{col_name}"] = round(
                float(centers_scaled_sorted[idx_t, j]), 4
            )
        centroid_rows.append(row_data)

    df_centroids = pd.DataFrame(centroid_rows)

    return df_out, X_scaled, explained_variance, optimal_k, df_centroids


def label_periode_data(df: pd.DataFrame) -> str:
    if "Tahun_Tes" in df.columns:
        vals = sorted([
            str(v).strip()
            for v in df["Tahun_Tes"].dropna().unique()
            if str(v).strip()
        ])
        if vals:
            return ", ".join(vals)
    return "Dataset Terunggah"


st.markdown('<div class="nav-folder-anchor"></div>', unsafe_allow_html=True)
col_widths = [0.65, 1.25, 1.05, 1.15, 1.05, 0.65, 0.95, 0.9, 1.1]
cols_nav = st.columns(col_widths)

for idx, page in enumerate(PAGES):
    with cols_nav[idx]:
        is_active = st.session_state["active_tab"] == page["id"]
        if st.button(
            page["label"],
            key=f"nav_{page['id']}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_tab"] = page["id"]
            st.rerun()

if st.session_state["active_tab"] == "home":
    st.markdown(
        """
        <div class="cover-wrapper">
            <div class="cover-badge">SISTEM ANALISIS & KLASTERISASI • UPA BAHASA POLNES</div>
            <h1 class="cover-title">
                Analisis Capaian <span class="highlight-mint">Subtes Program Studi</span> dan Klasterisasi Kemampuan <span class="highlight-purple">TOEFL Mahasiswa POLNES</span> Menggunakan K-Means Clustering
            </h1>
            <div class="flow-section-title" style="margin-top: 1.5rem;">Alur Tahapan Penelitian</div>
            <div class="flow-grid-top">
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #FFE066;">TAHAP 01</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Business Understanding</p>
                    <p class="flow-step-desc">Latar belakang masalah, tujuan & ruang lingkup penelitian.</p>
                </div>
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #FFA94D;">TAHAP 02</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Data Acquisition</p>
                    <p class="flow-step-desc">Sumber data UPA Bahasa, integrasi arsip & unggah dataset.</p>
                </div>
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #B197FC;">TAHAP 03</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Data Understanding</p>
                    <p class="flow-step-desc">Kamus atribut kolom, tipe data & pratinjau data mentah.</p>
                </div>
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #FF8787;">TAHAP 04</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Data Preparation</p>
                    <p class="flow-step-desc">Pembersihan missing values, seleksi fitur & normalisasi format.</p>
                </div>
            </div>
            <div class="flow-grid-top" style="margin-top: 10px;">
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #74C0FC;">TAHAP 05</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Exploratory Data Analysis</p>
                    <p class="flow-step-desc">Visualisasi distribusi skor, ringkasan data & prodi terlemah.</p>
                </div>
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #63E6BE;">TAHAP 06</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Evaluasi Model</p>
                    <p class="flow-step-desc">Reduksi PCA, Kurva Metode Elbow & Silhouette Plot.</p>
                </div>
                <div class="flow-card">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #38D9A9;">TAHAP 07</span>
                        <span style="font-weight: 800; font-size: 0.8rem;">→</span>
                    </div>
                    <p class="flow-step-name">Clustering</p>
                    <p class="flow-step-desc">Segmentasi Tier kemampuan mahasiswa sesuai dataset.</p>
                </div>
                <div class="flow-card" style="border: 2px dashed #10C35D;">
                    <div class="flow-card-top">
                        <span class="flow-step-num" style="background-color: #10C35D; color: white;">TAHAP 08</span>
                        <span style="font-weight: 800; font-size: 0.72rem;">SELESAI</span>
                    </div>
                    <p class="flow-step-name">Interpretasi Hasil</p>
                    <p class="flow-step-desc">Profil Tier, kelemahan subtes, prodi terlemah & rekomendasi UPA Bahasa.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif st.session_state["active_tab"] == "business":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 01 • PEMAHAMAN BISNIS & PENELITIAN</span>
            <h2 class="section-heading">Business Understanding</h2>
            <p class="section-desc">Definisi latar belakang kebutuhan UPA Bahasa POLNES, rumusan tujuan analisis, serta ruang lingkup klasterisasi skor TOEFL mahasiswa jenjang D3 dan D4 sesuai dataset yang diunggah.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown(
            """
            <div class="paper-card">
                <h4>Latar Belakang Masalah</h4>
                <p>UPA Bahasa Politeknik Negeri Samarinda (POLNES) menyelenggarakan tes TOEFL sebagai standar evaluasi kemampuan bahasa Inggris mahasiswa tingkat akhir (D3 & D4). Analisis ini memproses dataset yang diunggah mencakup rincian subtes maupun skor total komposit untuk memetakan:</p>
                <ul>
                    <li>Kelompok tingkatan kemampuan (<i>tier</i>) mahasiswa secara objektif.</li>
                    <li>Subtes spesifik (<i>Listening, Structure, Reading</i>) serta skor total sebagai acuan evaluasi tiap Program Studi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b2:
        st.markdown(
            """
            <div class="paper-card-accent">
                <h4>Tujuan & Manfaat Penelitian</h4>
                <ol>
                    <li><b>Reduksi & Ekstraksi Fitur:</b> Menggabungkan 3 subtes utama TOEFL serta skor Total menggunakan <i>Principal Component Analysis</i> (PCA).</li>
                    <li><b>Evaluasi & Klasterisasi:</b> Menentukan jumlah kelompok optimal menggunakan <b>Metode Elbow</b> & <b>Silhouette Plot</b>, lalu mengelompokkan mahasiswa dengan <b>K-Means Clustering</b>.</li>
                    <li><b>Rekomendasi Kebijakan:</b> Mengidentifikasi Program Studi dengan skor rata-rata terendah sebagai dasar program pelatihan bahasa.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif st.session_state["active_tab"] == "acquisition":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 02 • AKUISISI & SUMBER DATA</span>
            <h2 class="section-heading">Data Acquisition</h2>
            <p class="section-desc">Dokumentasi sumber perolehan data, kriteria sampel, tahapan integrasi file, serta unggah dataset D3 & D4 secara langsung.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_aq1, col_aq2 = st.columns(2)
    with col_aq1:
        st.markdown(
            """
            <div class="paper-card">
                <h4>1. Sumber & Otoritas Data</h4>
                <ul>
                    <li><b>Instansi Penyedia:</b> Unit Penunjang Akademik (UPA) Bahasa Politeknik Negeri Samarinda (POLNES).</li>
                    <li><b>Sifat Data:</b> Data sekunder hasil pelaksanaan tes TOEFL mahasiswa D3 dan D4.</li>
                    <li><b>Periode Analisis:</b> Mengikuti isi dataset yang diunggah ke sistem.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_aq2:
        st.markdown(
            """
            <div class="paper-card-accent">
                <h4>2. Proses Integrasi & Kriteria Data</h4>
                <ul>
                    <li><b>Pemrosesan Langsung File Unggahan:</b> Seluruh baris pada file yang diunggah diproses apa adanya tanpa filter tahun baku.</li>
                    <li><b>Pelacakan Asal Data (Audit Trail):</b> Jika tersedia pada file, atribut <code>Tahun_Tes</code>, <code>Sumber_File</code>, dan <code>Sheet</code> tetap dapat ditelusuri.</li>
                    <li><b>Format File Didukung:</b> Microsoft Excel (<code>.xlsx</code>, <code>.xls</code>) dan Comma-Separated Values (<code>.csv</code>).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Unggah Dataset TOEFL (D3 & D4)")
    uploaded_file = st.file_uploader(
        "Pilih file dataset (.xlsx, .xls, atau .csv)",
        type=["xlsx", "xls", "csv"],
    )

    if uploaded_file is not None:
        st.session_state["uploaded_file_cache"] = uploaded_file
        df_preview = load_toefl_data(uploaded_file)
        if not df_preview.empty:
            st.success(
                f"File **{uploaded_file.name}** berhasil diakuisisi. Total"
                f" **{len(df_preview)} baris** dan **{len(df_preview.columns)}"
                " kolom** siap dianalisis pada tahap **Data Understanding**."
            )
    elif st.session_state["uploaded_file_cache"] is not None:
        cached_name = st.session_state["uploaded_file_cache"].name
        st.info(
            f"Dataset **{cached_name}** sudah tersimpan aktif di memori sesi"
            " ini. Silakan lanjut ke tab **Data Understanding** atau unggah ulang"
            " jika ingin mengganti file."
        )

elif st.session_state["active_tab"] == "understanding":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 03 • PEMAHAMAN STRUKTUR & ATRIBUT DATA</span>
            <h2 class="section-heading">Data Understanding</h2>
            <p class="section-desc">Pemeriksaan dimensi dataset, kamus atribut kolom (identitas & fitur subtes/total), tipe data, serta pratinjau rekaman mentah sebelum pembersihan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["uploaded_file_cache"] is None:
        st.warning(
            "Belum ada dataset yang dimuat. Silakan buka tab **Data"
            " Acquisition** dan unggah file dataset terlebih dahulu."
        )
    else:
        df_raw = load_toefl_data(st.session_state["uploaded_file_cache"])
        if not df_raw.empty:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Rekaman Awal", f"{len(df_raw)} Baris")
            c2.metric("Jumlah Atribut", f"{len(df_raw.columns)} Kolom")
            c3.metric(
                "Total Program Studi",
                f"{df_raw['Prodi'].nunique() if 'Prodi' in df_raw.columns else '-'} Prodi",
            )
            c4.metric("Cakupan Data", label_periode_data(df_raw))

            st.markdown("<br>", unsafe_allow_html=True)

            col_u1, col_u2 = st.columns([1.2, 1])
            with col_u1:
                st.markdown(
                    """
                    <div class="paper-card">
                        <h4>Kamus Atribut Dataset (Data Dictionary)</h4>
                        <ul>
                            <li><b>No, Nama, NIM:</b> Atribut identitas mahasiswa peserta tes.</li>
                            <li><b>Prodi:</b> Program Studi asal mahasiswa jenjang D3 & D4 di POLNES.</li>
                            <li><b>Section 1:</b> Skor subtes <i>Listening Comprehension</i>.</li>
                            <li><b>Section 2:</b> Skor subtes <i>Structure & Written Expression</i>.</li>
                            <li><b>Section 3:</b> Skor subtes <i>Reading Comprehension</i>.</li>
                            <li><b>Total:</b> Skor akhir komposit TOEFL yang dilibatkan dalam pemodelan.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_u2:
                st.markdown(
                    """
                    <div class="paper-card-accent">
                        <h4>Ringkasan Kualitas & Tipe Kolom</h4>
                        <p style="margin-bottom: 0;">Tabel berikut menunjukkan tipe data terdeteksi dan jumlah nilai kosong (<i>missing values</i>) pada data mentah yang diunggah:</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                df_info = pd.DataFrame({
                    "Nama Kolom": df_raw.columns,
                    "Tipe Data": df_raw.dtypes.astype(str).values,
                    "Terisi": df_raw.notnull().sum().values,
                    "Kosong (Null)": df_raw.isnull().sum().values,
                })
                st.dataframe(
                    df_info, use_container_width=True, hide_index=True, height=270
                )

            st.subheader("Pratinjau Data Mentah (Raw Dataset Preview)")
            st.dataframe(df_raw, use_container_width=True)

elif st.session_state["active_tab"] == "preparation":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 04 • PRA-PEMROSESAN & PEMBERSIHAN DATA</span>
            <h2 class="section-heading">Data Preparation</h2>
            <p class="section-desc">Tahapan pembersihan kolom tak terpakai, konversi tipe data numerik pada skor subtes dan total, penghapusan nilai kosong, serta seleksi fitur pemodelan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["uploaded_file_cache"] is None:
        st.warning(
            "Harap unggah dataset terlebih dahulu pada tab **Data Acquisition**."
        )
    else:
        df_raw = load_toefl_data(st.session_state["uploaded_file_cache"])
        if not df_raw.empty:
            df, df_clean, kolom_fitur, kolom_identitas = get_clean_data(df_raw)
            total_data_awal = len(df)
            total_data_bersih = len(df_clean)
            data_dihapus = total_data_awal - total_data_bersih
            cols_tampil = susun_kolom_tampil(df_clean, kolom_identitas, kolom_fitur)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Data Mentah", f"{total_data_awal} Baris")
            c2.metric("Data Bersih Valid", f"{total_data_bersih} Mahasiswa")
            c3.metric("Baris Missing Dihapus", f"{data_dihapus} Baris")
            c4.metric("Fitur Utama Terpilih", f"{len(kolom_fitur)} Variabel")

            st.markdown("<br>", unsafe_allow_html=True)

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.markdown(
                    """
                    <div class="paper-card">
                        <h4>Langkah Pembersihan Data (Data Cleaning)</h4>
                        <ol>
                            <li><b>Penghapusan Kolom Kosong/Duplikat:</b> Menghapus kolom otomatis <code>Unnamed</code> dan baris kosong seluruhnya.</li>
                            <li><b>Standardisasi Tipe Numerik:</b> Mengonversi tanda koma menjadi titik dan mengubah kolom <code>Section 1</code>, <code>2</code>, <code>3</code>, serta <code>Total</code> ke format numerik.</li>
                            <li><b>Handling Missing Values:</b> Menghapus rekaman mahasiswa yang tidak memiliki skor lengkap.</li>
                        </ol>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_p2:
                st.markdown(
                    """
                    <div class="paper-card-accent">
                        <h4>Pemisahan Atribut Identitas & Fitur</h4>
                        <ul>
                            <li><b>Atribut Identitas:</b> <code>NIM</code>, <code>Nama</code>, dan <code>Prodi</code> dipertahankan untuk pelabelan dan tindak lanjut.</li>
                            <li><b>Variabel Fitur Klasterisasi:</b> Melibatkan <b>Section 1</b>, <b>Section 2</b>, <b>Section 3</b>, dan <b>Total</b>.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander(
                f"Lihat Detail Baris Data yang Dihapus ({data_dihapus} Baris"
                " karena Missing Values / Data Kosong)"
            ):
                if data_dihapus > 0:
                    df_dropped = df[~df.index.isin(df_clean.index)].copy()
                    st.warning(
                        "Berikut adalah daftar baris data mahasiswa yang dihapus pada"
                        " tahap *Handling Missing Values* karena memiliki nilai kosong"
                        " (NaN) pada kolom fitur utama:"
                    )
                    st.dataframe(df_dropped, use_container_width=True)
                else:
                    st.success(
                        "Tidak ada baris data yang dihapus. Seluruh data mentah"
                        " sudah lengkap dan valid!"
                    )

            st.subheader("Statistik Deskriptif Data Bersih")
            st.dataframe(
                df_clean[kolom_fitur].describe().T, use_container_width=True
            )

            st.subheader("Dataset Bersih Siap Eksplorasi & Pemodelan")
            st.dataframe(df_clean[cols_tampil], use_container_width=True)

elif st.session_state["active_tab"] == "eda":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 05 • EKSPLORASI VISUAL & POLA CAPAIAN</span>
            <h2 class="section-heading">Exploratory Data Analysis (EDA)</h2>
            <p class="section-desc">Visualisasi distribusi skor subtes dan total, pemetaan program studi dengan capaian rata-rata terendah, serta ringkasan rata-rata skor sesuai dataset yang diunggah.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["uploaded_file_cache"] is None:
        st.warning(
            "Harap unggah dataset terlebih dahulu pada tab **Data Acquisition**."
        )
    else:
        df_raw = load_toefl_data(st.session_state["uploaded_file_cache"])
        if not df_raw.empty:
            _, df_clean, _, _ = get_clean_data(df_raw)
            periode_label = label_periode_data(df_raw)
            hover_cols = [
                c for c in ["NIM", "Nama", "Prodi"] if c in df_clean.columns
            ]

            st.subheader("Visualisasi Distribusi Skor Subtes & Total")
            col_box1, col_box2 = st.columns(2)

            fitur_subtes = [
                c
                for c in ["Section 1", "Section 2", "Section 3"]
                if c in df_clean.columns
            ]
            fitur_total = [c for c in ["Total"] if c in df_clean.columns]

            with col_box1:
                st.markdown("**Distribusi Skor Subtes (Section 1 - 3)**")
                if fitur_subtes:
                    fig_box_sub = px.box(
                        df_clean,
                        y=fitur_subtes,
                        points="outliers",
                        hover_data=hover_cols,
                        color_discrete_sequence=["#10C35D", "#3A86FF", "#FF8A4C"],
                        labels={"value": "Skor Subtes", "variable": "Subtes TOEFL"},
                    )
                    fig_box_sub.update_layout(
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(color="#0A3D2E"),
                        xaxis=dict(
                            color="#0A3D2E",
                            tickfont=dict(color="#0A3D2E"),
                            title_font=dict(color="#0A3D2E"),
                        ),
                        yaxis=dict(
                            color="#0A3D2E",
                            tickfont=dict(color="#0A3D2E"),
                            title_font=dict(color="#0A3D2E"),
                        ),
                        height=380,
                    )
                    st.plotly_chart(fig_box_sub, use_container_width=True)

            with col_box2:
                st.markdown("**Distribusi Skor Total Komposit**")
                if fitur_total:
                    fig_box_tot = px.box(
                        df_clean,
                        y=fitur_total,
                        points="outliers",
                        hover_data=hover_cols,
                        color_discrete_sequence=["#B197FC"],
                        labels={"value": "Skor Total", "variable": "Komposit"},
                    )
                    fig_box_tot.update_layout(
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(color="#0A3D2E"),
                        xaxis=dict(
                            color="#0A3D2E",
                            tickfont=dict(color="#0A3D2E"),
                            title_font=dict(color="#0A3D2E"),
                        ),
                        yaxis=dict(
                            color="#0A3D2E",
                            tickfont=dict(color="#0A3D2E"),
                            title_font=dict(color="#0A3D2E"),
                        ),
                        height=380,
                    )
                    st.plotly_chart(fig_box_tot, use_container_width=True)

            st.markdown("---")
            st.subheader("Analisis Program Studi dengan Skor Rata-Rata Terendah")
            st.markdown(
                "Memetakan program studi dengan capaian rata-rata paling rendah pada"
                " masing-masing subtes TOEFL pada dataset yang diunggah."
            )

            if "Prodi" in df_clean.columns:
                df_prodi_ringkas = (
                    df_clean.groupby("Prodi")
                    .agg(
                        Rata_Section1=("Section 1", "mean"),
                        Rata_Section2=("Section 2", "mean"),
                        Rata_Section3=("Section 3", "mean"),
                    )
                    .reset_index()
                )

                s1_w = df_prodi_ringkas.loc[
                    df_prodi_ringkas["Rata_Section1"].idxmin()
                ]
                s2_w = df_prodi_ringkas.loc[
                    df_prodi_ringkas["Rata_Section2"].idxmin()
                ]
                s3_w = df_prodi_ringkas.loc[
                    df_prodi_ringkas["Rata_Section3"].idxmin()
                ]

                ringkasan_prodi = [{
                    "Cakupan Data": periode_label,
                    "Section 1 Terlemah": (
                        f"{s1_w['Prodi']} ({s1_w['Rata_Section1']:.1f})"
                    ),
                    "Section 2 Terlemah": (
                        f"{s2_w['Prodi']} ({s2_w['Rata_Section2']:.1f})"
                    ),
                    "Section 3 Terlemah": (
                        f"{s3_w['Prodi']} ({s3_w['Rata_Section3']:.1f})"
                    ),
                }]

                data_chart_lemah = [
                    {
                        "Cakupan": periode_label,
                        "Section": sec_name,
                        "Label_Prodi": f"{row_w['Prodi']} ({row_w[col_rata]:.1f})",
                        "Skor": row_w[col_rata],
                    }
                    for sec_name, row_w, col_rata in [
                        ("Section 1", s1_w, "Rata_Section1"),
                        ("Section 2", s2_w, "Rata_Section2"),
                        ("Section 3", s3_w, "Rata_Section3"),
                    ]
                ]

                df_vis_lemah = pd.DataFrame(data_chart_lemah)
                fig_hbar = px.bar(
                    df_vis_lemah,
                    x="Skor",
                    y="Cakupan",
                    color="Section",
                    barmode="group",
                    orientation="h",
                    text="Label_Prodi",
                    color_discrete_map={
                        "Section 1": "#2EC4B6",
                        "Section 2": "#3B82F6",
                        "Section 3": "#F97316",
                    },
                    labels={
                        "Skor": "Skor Rata-Rata Terendah",
                        "Cakupan": "Cakupan Dataset",
                        "Section": "Subtes Section",
                    },
                    height=340,
                    category_orders={
                        "Section": ["Section 1", "Section 2", "Section 3"]
                    },
                )
                fig_hbar.update_traces(textposition="auto", textfont_size=11)
                fig_hbar.update_layout(
                    yaxis=dict(
                        type="category",
                        color="#0A3D2E",
                        tickfont=dict(color="#0A3D2E"),
                        title_font=dict(color="#0A3D2E"),
                    ),
                    xaxis=dict(
                        range=[0, 62],
                        color="#0A3D2E",
                        tickfont=dict(color="#0A3D2E"),
                        title_font=dict(color="#0A3D2E"),
                    ),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(color="#0A3D2E"),
                )
                st.plotly_chart(fig_hbar, use_container_width=True)

                with st.expander("Lihat Tabel Rekapitulasi Detail Prodi Terlemah"):
                    st.dataframe(
                        pd.DataFrame(ringkasan_prodi),
                        use_container_width=True,
                        hide_index=True,
                    )

            st.markdown("---")
            st.subheader("Ringkasan Rata-Rata Skor Dataset")
            col_tr1, col_tr2 = st.columns(2)

            with col_tr1:
                st.markdown("**Rata-Rata Skor Subtes (Section 1 - 3)**")
                df_rata_sub = pd.DataFrame({
                    "Subtes": ["Section 1", "Section 2", "Section 3"],
                    "Rata-Rata": [
                        df_clean["Section 1"].mean(),
                        df_clean["Section 2"].mean(),
                        df_clean["Section 3"].mean(),
                    ],
                })
                fig_rata_sub = px.bar(
                    df_rata_sub,
                    x="Subtes",
                    y="Rata-Rata",
                    text="Rata-Rata",
                    color="Subtes",
                    color_discrete_map={
                        "Section 1": "#10C35D",
                        "Section 2": "#3A86FF",
                        "Section 3": "#FF8A4C",
                    },
                    labels={"Rata-Rata": "Rata-Rata Skor Subtes"},
                    height=360,
                )
                fig_rata_sub.update_traces(
                    texttemplate="%{text:.1f}",
                    textposition="outside",
                    cliponaxis=False,
                )
                fig_rata_sub.update_layout(
                    xaxis=dict(
                        color="#0A3D2E",
                        tickfont=dict(color="#0A3D2E"),
                        title_font=dict(color="#0A3D2E"),
                    ),
                    yaxis=dict(
                        color="#0A3D2E",
                        tickfont=dict(color="#0A3D2E"),
                        title_font=dict(color="#0A3D2E"),
                    ),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(color="#0A3D2E"),
                    showlegend=False,
                )
                st.plotly_chart(fig_rata_sub, use_container_width=True)

            with col_tr2:
                st.markdown("**Rata-Rata Skor Total Komposit**")
                if "Total" in df_clean.columns:
                    rata_tot = df_clean["Total"].mean()
                    df_rata_tot = pd.DataFrame({
                        "Periode": [periode_label],
                        "Rata-Rata Skor Total": [rata_tot],
                    })
                    fig_rata_tot = px.bar(
                        df_rata_tot,
                        x="Periode",
                        y="Rata-Rata Skor Total",
                        text="Rata-Rata Skor Total",
                        color_discrete_sequence=["#B197FC"],
                        height=360,
                    )
                    fig_rata_tot.update_traces(
                        texttemplate="%{text:.1f}",
                        textposition="outside",
                        cliponaxis=False,
                    )
                    fig_rata_tot.update_layout(
                        xaxis=dict(
                            type="category",
                            color="#0A3D2E",
                            tickfont=dict(color="#0A3D2E"),
                            title_font=dict(color="#0A3D2E"),
                        ),
                        yaxis=dict(
                            color="#0A3D2E",
                            tickfont=dict(color="#0A3D2E"),
                            title_font=dict(color="#0A3D2E"),
                        ),
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(color="#0A3D2E"),
                    )
                    st.plotly_chart(fig_rata_tot, use_container_width=True)

elif st.session_state["active_tab"] == "evaluasi":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 06 • VALIDASI & PENENTUAN K OPTIMAL</span>
            <h2 class="section-heading">Evaluasi Model (Metode Elbow & Silhouette Plot)</h2>
            <p class="section-desc">Pengujian titik siku elbow serta perbandingan Silhouette Score untuk kandidat nilai K sebelum dan sesudah titik optimal pada dataset yang diunggah.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["uploaded_file_cache"] is None:
        st.warning(
            "Harap unggah dataset terlebih dahulu pada tab **Data Acquisition**."
        )
    else:
        df_raw = load_toefl_data(st.session_state["uploaded_file_cache"])
        if not df_raw.empty:
            _, df_clean, kolom_fitur, _ = get_clean_data(df_raw)
            df_clustered, X_scaled, explained_variance, optimal_k, _ = (
                jalankan_clustering_cached(df_clean, kolom_fitur)
            )

            with st.spinner("Memuat perhitungan evaluasi model..."):
                (
                    inertia,
                    K_range,
                    perbandingan_k,
                    sil_scores_dict,
                    df_eval_summary,
                ) = hitung_evaluasi_full(
                    tuple(map(tuple, X_scaled)),
                    optimal_k,
                    k_min_range=1,
                    k_max_range=7,
                )

            k_min_cand = min(perbandingan_k)
            k_max_cand = max(perbandingan_k)
            k_label_str = ", ".join(str(k) for k in perbandingan_k)

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Titik Siku Optimal (Elbow)",
                f"K = {optimal_k} (Kandidat: {k_label_str})",
            )
            m2.metric(
                "Explained Variance (PCA - PC1)", f"{explained_variance:.2f}%"
            )
            m3.metric(
                "Silhouette Score (K terpilih)",
                f"{sil_scores_dict[optimal_k]['score']:.2f}",
            )

            st.markdown("<br>", unsafe_allow_html=True)

            st.subheader(
                f"Tabel Perbandingan Rata-Rata Silhouette Score (K = {k_label_str})"
            )
            st.markdown(
                "Sesuai prosedur analisis, pengujian dilakukan pada titik"
                " optimal hasil Elbow serta nilai sebelum dan sesudahnya untuk"
                " mencari kualitas klaster terbaik:"
            )
            st.dataframe(
                df_eval_summary, use_container_width=True, hide_index=True
            )

            st.markdown("<br>", unsafe_allow_html=True)

            col_ev1, col_ev2 = st.columns(2)
            with col_ev1:
                st.subheader("Kurva Metode Elbow (Kandidat K)")
                fig_elbow = px.line(
                    x=K_range,
                    y=inertia,
                    markers=True,
                    labels={
                        "x": "Jumlah Klaster (K)",
                        "y": "Nilai Inertia (WCSS)",
                    },
                )
                fig_elbow.update_traces(
                    line=dict(color="#10C35D", width=3),
                    marker=dict(size=9, color="#0A3D2E"),
                )

                fig_elbow.add_vrect(
                    x0=k_min_cand - 0.2,
                    x1=k_max_cand + 0.2,
                    fillcolor="rgba(255, 138, 76, 0.14)",
                    line_width=2,
                    line_dash="dash",
                    line_color="#FF8A4C",
                    annotation_text=(
                        f"Area Kandidat K ({k_min_cand} - {k_max_cand})"
                    ),
                    annotation_position="top left",
                    annotation_font=dict(color="#D9531E", size=11),
                )

                fig_elbow.add_vline(
                    x=optimal_k,
                    line_dash="dot",
                    line_color="#0A3D2E",
                    line_width=2,
                    annotation_text=f"Optimal (K = {optimal_k})",
                    annotation_position="bottom right",
                    annotation_font=dict(color="#0A3D2E", size=11),
                )

                fig_elbow.update_layout(
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(color="#0A3D2E"),
                    xaxis=dict(
                        dtick=1,
                        color="#0A3D2E",
                        tickfont=dict(color="#0A3D2E"),
                        title_font=dict(color="#0A3D2E"),
                    ),
                    yaxis=dict(
                        color="#0A3D2E",
                        tickfont=dict(color="#0A3D2E"),
                        title_font=dict(color="#0A3D2E"),
                    ),
                )
                st.plotly_chart(fig_elbow, use_container_width=True)

            with col_ev2:
                st.subheader("Ringkasan Hasil Evaluasi Elbow")
                st.markdown(
                    f"""
                    <div class="paper-card">
                        <h4>Catatan Analisis:</h4>
                        <ul>
                            <li><b>Metode Elbow:</b> Titik siku optimal tercatat pada <b>K = {optimal_k}</b>.</li>
                            <li><b>Area Kotak Kandidat (K = {k_min_cand} s.d. {k_max_cand}):</b> Mengambil nilai sebelum (<i>K = {k_min_cand}</i>) dan sesudah (<i>K = {k_max_cand}</i>) titik siku optimal sebagai kandidat pembanding.</li>
                            <li><b>Silhouette Analysis:</b> Digunakan untuk menguji tingkat pemisahan antar klaster pada kandidat <b>K = {k_label_str}</b> di bagian bawah.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader(
                f"Perbandingan Silhouette Plot untuk Kandidat Nilai K (K = {k_label_str})"
            )
            st.markdown(
                "Berikut adalah sebaran Silhouette Plot secara berdampingan untuk"
                " mengevaluasi kualitas pemisahan klaster pada rentang kandidat"
                f" **K = {k_label_str}**:"
            )

            cols_list = st.columns(len(perbandingan_k))

            for idx, k_val in enumerate(perbandingan_k):
                cluster_labels = sil_scores_dict[k_val]["labels"]
                silhouette_vals = sil_scores_dict[k_val]["vals"]
                avg_silhouette = sil_scores_dict[k_val]["score"]

                fig, ax = plt.subplots(figsize=(5, 3.5))
                y_lower = 10
                colors = [
                    "#3B82F6",
                    "#F97316",
                    "#10C35D",
                    "#B197FC",
                    "#FF8787",
                ]

                for i in range(k_val):
                    ith_cluster_silhouette_values = silhouette_vals[
                        cluster_labels == i
                    ]
                    ith_cluster_silhouette_values.sort()
                    size_cluster_i = ith_cluster_silhouette_values.shape[0]
                    y_upper = y_lower + size_cluster_i

                    color = colors[i % len(colors)]
                    ax.fill_betweenx(
                        np.arange(y_lower, y_upper),
                        0,
                        ith_cluster_silhouette_values,
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.7,
                    )
                    ax.text(
                        -0.05,
                        y_lower + 0.5 * size_cluster_i,
                        f"C{i+1}",
                        fontsize=8,
                    )
                    y_lower = y_upper + 10

                ax.axvline(
                    x=avg_silhouette,
                    color="red",
                    linestyle="--",
                    label=f"Avg: {avg_silhouette:.2f}",
                )
                ax.set_xlabel("Silhouette Coefficient", fontsize=9)
                ax.set_ylabel("Cluster Label", fontsize=9)
                ax.set_title(
                    f"Silhouette Plot untuk K = {k_val}",
                    fontsize=10,
                    fontweight="bold",
                )
                ax.legend(loc="upper right", fontsize=8)
                ax.set_facecolor("#F8FAFC")
                fig.patch.set_facecolor("#FFFFFF")

                with cols_list[idx]:
                    st.pyplot(fig)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="paper-card">
                    <h4>Kesimpulan Evaluasi Model:</h4>
                    <ul>
                        <li><b>Analisis Kandidat K:</b> Berdasarkan pengujian pada area kandidat <b>K = {k_label_str}</b>, nilai <b>K = {optimal_k}</b> dievaluasi untuk melihat keseimbangan sebaran anggota tier dan pemisahan klaster pada dataset yang diunggah.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

elif st.session_state["active_tab"] == "clustering":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 07 • HASIL PENGELOMPOKAN TIER</span>
            <h2 class="section-heading">Clustering (Segmentasi Tier Kemampuan TOEFL)</h2>
            <p class="section-desc">Ringkasan distribusi jumlah mahasiswa per tier hasil algoritma K-Means beserta tabel master dengan filter spesifik per tier.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["uploaded_file_cache"] is None:
        st.warning(
            "Harap unggah dataset terlebih dahulu pada tab **Data Acquisition**."
        )
    else:
        df_raw = load_toefl_data(st.session_state["uploaded_file_cache"])
        if not df_raw.empty:
            _, df_clean, kolom_fitur, kolom_identitas = get_clean_data(df_raw)
            df_clustered, _, _, optimal_k, _ = jalankan_clustering_cached(
                df_clean, kolom_fitur
            )
            cols_cluster_tampil = susun_kolom_tampil(
                df_clustered,
                kolom_identitas,
                kolom_fitur,
                extra_cols=["PC1", "Level_Tier"],
            )

            st.subheader(f"Ringkasan Distribusi {optimal_k} Tier Kemampuan")
            tier_cols = st.columns(optimal_k)
            for i in range(optimal_k):
                t_name = f"Tier {i+1}"
                jml_t = len(df_clustered[df_clustered["Level_Tier"] == t_name])
                pct_t = (jml_t / len(df_clustered)) * 100
                with tier_cols[i]:
                    st.metric(
                        label=f"{t_name} Capaian",
                        value=f"{jml_t} Mhs",
                        delta=f"{pct_t:.1f}% dari total",
                    )

            st.markdown("---")
            st.subheader("Daftar Mahasiswa Berdasarkan Filter Tier")

            list_opsi_tier = ["Semua Tier"] + [
                f"Tier {i+1}" for i in range(optimal_k)
            ]
            pilih_filter_tier = st.selectbox(
                "Filter Tabel Berdasarkan Kategori Tier:",
                list_opsi_tier,
            )

            if pilih_filter_tier == "Semua Tier":
                df_tabel_tampil = df_clustered
            else:
                df_tabel_tampil = df_clustered[
                    df_clustered["Level_Tier"] == pilih_filter_tier
                ]

            st.markdown(
                f"Menampilkan **{len(df_tabel_tampil)} mahasiswa** untuk"
                f" kategori: **{pilih_filter_tier}**"
            )
            st.dataframe(
                df_tabel_tampil[cols_cluster_tampil],
                use_container_width=True,
                height=400,
            )

            st.markdown("---")
            st.subheader("Ekspor Laporan Akhir Clustering")

            output = io.BytesIO()
            tabel_hasil_akhir = df_clustered[cols_cluster_tampil].copy()

            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                tabel_hasil_akhir.to_excel(
                    writer, index=False, sheet_name="Laporan_Clustering"
                )

            excel_data = output.getvalue()

            st.download_button(
                label="Unduh File Excel Laporan Akhir (.xlsx)",
                data=excel_data,
                file_name="hasil_analisis_toefl_d3_d4.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ),
            )

elif st.session_state["active_tab"] == "interpretasi":
    st.markdown(
        """
        <div class="page-header-box">
            <span class="folder-tag">TAHAP 08 • FINAL CENTROID, KELEMAHAN SUBTES & PRODI TERBANYAK</span>
            <h2 class="section-heading">Interpretasi Hasil Klasterisasi TOEFL</h2>
            <p class="section-desc">Menampilkan Final Centroid tiap tier, 2 subtes dengan centroid terendah pada masing-masing tier, Program Studi terbanyak pada subtes terendah tersebut, serta sebaran persentase tiap Prodi per Tier.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["uploaded_file_cache"] is None:
        st.warning(
            "Harap unggah dataset terlebih dahulu pada tab **Data Acquisition**."
        )
    else:
        df_raw = load_toefl_data(st.session_state["uploaded_file_cache"])
        if not df_raw.empty:
            _, df_clean, kolom_fitur, kolom_identitas = get_clean_data(df_raw)
            df_clustered, _, _, optimal_k, df_centroids = jalankan_clustering_cached(
                df_clean, kolom_fitur
            )

            subtes_cols = ["Section 1", "Section 2", "Section 3"]
            df_clustered["Section_Terlemah"] = df_clustered[subtes_cols].idxmin(
                axis=1
            )

            warna_sec = {
                "Section 1": "#10C35D",
                "Section 2": "#3A86FF",
                "Section 3": "#FF8A4C",
            }
            judul_sec = {
                "Section 1": "Section 1 (Listening)",
                "Section 2": "Section 2 (Structure)",
                "Section 3": "Section 3 (Reading)",
            }

            # =============================================================
            # BAGIAN 1: FINAL CENTROID TIAP TIER
            # =============================================================
            st.subheader("1. Final Centroid (Titik Pusat Akhir Tiap Tier)")
            st.markdown(
                "Tabel berikut menampilkan koordinat **Final Centroid** dari"
                " algoritma K-Means pada setiap tier, baik dalam **skala skor"
                " TOEFL asli** maupun **nilai terstandarisasi (Z-score)** yang"
                " digunakan saat perhitungan jarak:"
            )
            st.dataframe(df_centroids, use_container_width=True, hide_index=True)

            cols_centroid_sub = [
                f"Centroid {c}"
                for c in subtes_cols
                if f"Centroid {c}" in df_centroids.columns
            ]
            if cols_centroid_sub:
                df_cent_melt = df_centroids.melt(
                    id_vars=["Tier"],
                    value_vars=cols_centroid_sub,
                    var_name="Subtes",
                    value_name="Skor Centroid",
                )
                df_cent_melt["Subtes"] = df_cent_melt["Subtes"].str.replace(
                    "Centroid ", "", regex=False
                )
                fig_cent = px.bar(
                    df_cent_melt,
                    x="Tier",
                    y="Skor Centroid",
                    color="Subtes",
                    barmode="group",
                    text="Skor Centroid",
                    color_discrete_map=warna_sec,
                    height=320,
                )
                fig_cent.update_traces(
                    texttemplate="%{text:.2f}", textposition="outside"
                )
                fig_cent.update_layout(
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(color="#0A3D2E"),
                    yaxis=dict(
                        range=[0, max(df_cent_melt["Skor Centroid"]) * 1.18],
                        color="#0A3D2E",
                    ),
                    xaxis=dict(color="#0A3D2E"),
                )
                st.plotly_chart(fig_cent, use_container_width=True)

            st.markdown("---")

            # =============================================================
            # BAGIAN 2: 2 SUBTES CENTROID TERENDAH & PRODI TERBANYAK PER TIER
            # =============================================================
            st.subheader(
                "2. Dua Subtes Centroid Terendah per Tier & Prodi Terbanyaknya"
            )
            st.markdown(
                "Berdasarkan nilai **Final Centroid** di atas, dipilih **2"
                " subtes dengan centroid terendah** pada masing-masing tier,"
                " lalu dipetakan program studi dengan jumlah mahasiswa terbanyak"
                " yang lemah pada kedua subtes tersebut:"
            )

            ringkasan_2_terendah = []

            for idx_t in range(1, optimal_k + 1):
                t_label = f"Tier {idx_t}"
                sub_t = df_clustered[df_clustered["Level_Tier"] == t_label].copy()
                row_c = df_centroids[df_centroids["Tier"] == t_label]
                total_t = len(sub_t)

                if row_c.empty or total_t == 0:
                    continue

                r_cent = row_c.iloc[0]
                sec_terurut = sorted(
                    subtes_cols,
                    key=lambda s: float(r_cent[f"Centroid {s}"]),
                )
                dua_sec_rendah = sec_terurut[:2]

                if idx_t == 1:
                    badge_tier = "Prioritas Utama (Capaian Terendah)"
                elif idx_t == optimal_k:
                    badge_tier = "Capaian Tertinggi"
                else:
                    badge_tier = "Kelompok Menengah"

                st.markdown(
                    f"### {t_label} — {badge_tier} ({total_t} Mahasiswa)"
                )
                st.markdown(
                    f"Dua subtes dengan nilai centroid terendah pada **{t_label}**: "
                    f"**{judul_sec[dua_sec_rendah[0]]}** "
                    f"(Centroid: **{r_cent[f'Centroid {dua_sec_rendah[0]}']:.2f}**) dan "
                    f"**{judul_sec[dua_sec_rendah[1]]}** "
                    f"(Centroid: **{r_cent[f'Centroid {dua_sec_rendah[1]}']:.2f}**)"
                )

                cols_dua = st.columns(2)
                info_prodi_list = []

                for i_s, sec_name in enumerate(dua_sec_rendah):
                    df_sec_lemah = sub_t[sub_t["Section_Terlemah"] == sec_name]
                    jml_lemah = len(df_sec_lemah)
                    pct_lemah_tier = (
                        (jml_lemah / total_t * 100) if total_t > 0 else 0
                    )

                    with cols_dua[i_s]:
                        if "Prodi" in df_sec_lemah.columns and not df_sec_lemah.empty:
                            vc_p = df_sec_lemah["Prodi"].value_counts()
                            prodi_top = vc_p.index[0]
                            jml_top = int(vc_p.iloc[0])
                            pct_top = (
                                (jml_top / jml_lemah * 100)
                                if jml_lemah > 0
                                else 0
                            )

                            st.metric(
                                label=(
                                    f"{judul_sec[sec_name]} • Centroid:"
                                    f" {r_cent[f'Centroid {sec_name}']:.2f}"
                                    f" ({jml_lemah} mhs / {pct_lemah_tier:.1f}%)"
                                ),
                                value=prodi_top,
                                delta=(
                                    f"Terbanyak: {jml_top} mhs ({pct_top:.1f}%"
                                    f" dari {jml_lemah} mhs)"
                                ),
                            )
                            info_prodi_list.append(
                                f"{sec_name}: {prodi_top} ({jml_top} mhs)"
                            )

                            df_top5 = vc_p.head(5).reset_index()
                            df_top5.columns = ["Prodi", "Jumlah"]

                            fig_2r = px.bar(
                                df_top5,
                                x="Jumlah",
                                y="Prodi",
                                orientation="h",
                                text="Jumlah",
                                color_discrete_sequence=[warna_sec[sec_name]],
                                height=210,
                            )
                            fig_2r.update_traces(
                                textposition="outside", cliponaxis=False
                            )
                            fig_2r.update_yaxes(
                                autorange="reversed",
                                title="",
                                color="#0A3D2E",
                                tickfont=dict(color="#0A3D2E", size=10),
                            )
                            fig_2r.update_xaxes(
                                title="Jumlah Mahasiswa",
                                range=[0, max(jml_top * 1.28, 3)],
                                color="#0A3D2E",
                                tickfont=dict(color="#0A3D2E", size=10),
                            )
                            fig_2r.update_layout(
                                paper_bgcolor="#FFFFFF",
                                plot_bgcolor="#F8FAFC",
                                font=dict(color="#0A3D2E"),
                                margin=dict(l=5, r=15, t=8, b=8),
                            )
                            st.plotly_chart(fig_2r, use_container_width=True)
                        else:
                            st.metric(
                                label=(
                                    f"{judul_sec[sec_name]} • Centroid:"
                                    f" {r_cent[f'Centroid {sec_name}']:.2f}"
                                ),
                                value="0 Mhs",
                                delta="Tidak ada data prodi",
                            )
                            info_prodi_list.append(f"{sec_name}: -")

                ringkasan_2_terendah.append({
                    "Tier": t_label,
                    "Total Mhs": f"{total_t} mhs",
                    "2 Subtes Centroid Terendah": (
                        f"{dua_sec_rendah[0]} ({r_cent[f'Centroid {dua_sec_rendah[0]}']:.2f}), "
                        f"{dua_sec_rendah[1]} ({r_cent[f'Centroid {dua_sec_rendah[1]}']:.2f})"
                    ),
                    "Prodi Terbanyak per Subtes Rendah": " | ".join(
                        info_prodi_list
                    ),
                })

                cols_tampil_t = susun_kolom_tampil(
                    sub_t,
                    kolom_identitas,
                    kolom_fitur,
                    extra_cols=["Section_Terlemah", "Level_Tier"],
                )
                with st.expander(
                    f"Lihat Data Mahasiswa {t_label} ({total_t} Mahasiswa)"
                ):
                    st.dataframe(sub_t[cols_tampil_t], use_container_width=True)

                st.markdown("<br>", unsafe_allow_html=True)

            if ringkasan_2_terendah:
                st.subheader(
                    "3. Tabel Rekapitulasi 2 Subtes Terendah & Prodi Terbanyak"
                )
                st.dataframe(
                    pd.DataFrame(ringkasan_2_terendah),
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("---")

            # =============================================================
            # BAGIAN 4: TABEL RINGKAS PERSENTASE SETIAP PRODI PER TIER
            # =============================================================
            st.subheader(
                "4. Sebaran Persentase Setiap Program Studi per Tier"
            )
            st.markdown(
                "Tabel berikut merangkum persentase dan jumlah mahasiswa pada"
                " setiap Program Studi yang masuk ke masing-masing Tier"
                " (total per Program Studi = **100%**):"
            )

            if "Prodi" in df_clustered.columns:
                tier_order = [f"Tier {i}" for i in range(1, optimal_k + 1)]

                ct_count = pd.crosstab(
                    df_clustered["Prodi"], df_clustered["Level_Tier"]
                ).reindex(columns=tier_order, fill_value=0)

                ct_pct = (
                    pd.crosstab(
                        df_clustered["Prodi"],
                        df_clustered["Level_Tier"],
                        normalize="index",
                    ).reindex(columns=tier_order, fill_value=0)
                    * 100
                )

                df_ringkas = pd.DataFrame({
                    "Program Studi": ct_count.index,
                    "Total Mhs": ct_count.sum(axis=1).values,
                    "_sort_t1": (
                        ct_pct["Tier 1"].values
                        if "Tier 1" in ct_pct.columns
                        else ct_count.sum(axis=1).values
                    ),
                })

                for t_col in tier_order:
                    df_ringkas[t_col] = [
                        f"<strong>{p:.1f}%</strong> ({c} mhs)"
                        for p, c in zip(ct_pct[t_col], ct_count[t_col])
                    ]

                df_ringkas = (
                    df_ringkas.sort_values(
                        by=["_sort_t1", "Total Mhs"], ascending=[False, False]
                    )
                    .drop(columns=["_sort_t1"])
                    .reset_index(drop=True)
                )

                headers = ["Program Studi", "Total Mhs"] + tier_order
                th_html = "".join(f"<th>{h}</th>" for h in headers)

                rows_html_list = []
                for _, r in df_ringkas.iterrows():
                    tds = [
                        f"<td>{r['Program Studi']}</td>",
                        f"<td>{int(r['Total Mhs'])}</td>",
                    ]
                    for t_col in tier_order:
                        tds.append(f"<td>{r[t_col]}</td>")
                    rows_html_list.append(f"<tr>{''.join(tds)}</tr>")

                tbody_html = "".join(rows_html_list)

                st.markdown(
                    f"""
                    <style>
                    .prodi-tier-wrap {{
                        max-height: 420px;
                        overflow-y: auto;
                        overflow-x: auto;
                        border: 1px solid #E5E7EB;
                        border-radius: 8px;
                        background-color: #FFFFFF;
                    }}
                    .prodi-tier-table {{
                        width: 100%;
                        border-collapse: collapse;
                        font-size: 0.9rem;
                        color: #0A3D2E;
                    }}
                    .prodi-tier-table th {{
                        position: sticky;
                        top: 0;
                        background-color: #F9FAFB;
                        color: #4B5563;
                        font-weight: 600;
                        text-align: left;
                        padding: 10px 14px;
                        border-bottom: 1px solid #E5E7EB;
                        z-index: 1;
                    }}
                    .prodi-tier-table td {{
                        text-align: left;
                        padding: 9px 14px;
                        border-bottom: 1px solid #F3F4F6;
                        color: #0A3D2E;
                    }}
                    .prodi-tier-table tr:hover td {{
                        background-color: #F8FAFC;
                    }}
                    </style>
                    <div class="prodi-tier-wrap">
                        <table class="prodi-tier-table">
                            <thead><tr>{th_html}</tr></thead>
                            <tbody>{tbody_html}</tbody>
                        </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                
            st.markdown("---")

            # =============================================================
            # BAGIAN 5: INSIGHT UNTUK MITRA BERDASARKAN FINAL CENTROID
            # =============================================================
            st.subheader("5. Insight untuk Mitra")

            df_t1 = df_clustered[df_clustered["Level_Tier"] == "Tier 1"]
            row_c1 = df_centroids[df_centroids["Tier"] == "Tier 1"]

            if not df_t1.empty and not row_c1.empty:
                jml_t1 = len(df_t1)
                r1 = row_c1.iloc[0]
                dua_sec_t1 = sorted(
                    subtes_cols,
                    key=lambda s: float(r1[f"Centroid {s}"]),
                )[:2]

                detail_dua_t1 = []
                for sec_k in dua_sec_t1:
                    sub_sec_t1 = df_t1[df_t1["Section_Terlemah"] == sec_k]
                    jml_s = len(sub_sec_t1)
                    if "Prodi" in sub_sec_t1.columns and not sub_sec_t1.empty:
                        vc_ps = sub_sec_t1["Prodi"].value_counts()
                        p_top = vc_ps.index[0]
                        c_top = int(vc_ps.iloc[0])
                        detail_dua_t1.append(
                            f"<b>{sec_k}</b> (Centroid {r1[f'Centroid {sec_k}']:.2f},"
                            f" lemah {jml_s} mhs — terbanyak dari <b>{p_top}</b>"
                            f" sebanyak <b>{c_top} mhs</b>)"
                        )
                    else:
                        detail_dua_t1.append(
                            f"<b>{sec_k}</b> (Centroid {r1[f'Centroid {sec_k}']:.2f},"
                            f" lemah {jml_s} mhs)"
                        )

                st.markdown(
                    f"""
                    <div class="paper-card">
                        <h4>Insight Fakta untuk Mitra Berdasarkan Final Centroid</h4>
                        <ul>
                            <li><b>Prioritas Utama Tier 1 ({jml_t1} mhs):</b> Berdasarkan nilai Final Centroid terendah, dua titik kelemahan utama pada Tier 1 adalah {detail_dua_t1[0]} dan {detail_dua_t1[1]}.</li>
                            <li><b>Perbedaan Karakteristik Antar-Tier:</b> Setiap tier memiliki kombinasi 2 subtes centroid terendah dan sebaran Program Studi yang berbeda (sebagaimana terangkum pada Tabel Rekapitulasi di atas), sehingga program penguatan TOEFL oleh UPA Bahasa dapat difokuskan sesuai kebutuhan subtes dan Program Studi pada masing-masing tier.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )