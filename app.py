import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ===== Konfigurasi halaman =====
# Kenapa di paling atas: st.set_page_config() WAJIB dipanggil sebelum komponen
# Streamlit lain, kalau tidak akan error.
st.set_page_config(
    page_title="Dashboard DBD Jabodetabek",
    page_icon="🦟",
    layout="wide"   # "wide" supaya chart lebih lega, bukan kepepet di tengah
)

# ===== Load data (dengan cache) =====
# Kenapa @st.cache_data: tanpa ini, Streamlit re-load CSV dari disk SETIAP KALI
# ada interaksi (klik filter, geser slider, dst). Dengan cache, CSV cuma dibaca
# sekali, lalu disimpan di memori untuk dipakai ulang -> app jadi jauh lebih responsif.
@st.cache_data
def load_data():
    df = pd.read_csv("data/Indo_Dataset_DBD_BigData.csv")
    df['date_month'] = pd.to_datetime(df['date_month'])
    return df

df = load_data()

model = joblib.load("data/model_xgboost.pkl")
scaler = joblib.load("data/scaler_xgboost.pkl")

# ===== Judul & deskripsi =====
st.title("🦟 Dashboard Analisis DBD Jabodetabek")
st.markdown("Kelompok 7 — Big Data: Eksplorasi data, cuaca, dan risiko DBD di wilayah Jabodetabek (2015-2020)")

# ===== Sidebar untuk filter =====
# Kenapa sidebar: filter yang dipakai di banyak chart sebaiknya ditaruh di satu
# tempat (sidebar), bukan diulang-ulang di tiap bagian halaman.
st.sidebar.header("Filter")

selected_regions = st.sidebar.multiselect(
    "Pilih Wilayah",
    options=sorted(df['region'].unique()),
    default=sorted(df['region'].unique())  # default: semua wilayah terpilih
)

selected_years = st.sidebar.slider(
    "Rentang Tahun",
    min_value=int(df['year'].min()),
    max_value=int(df['year'].max()),
    value=(int(df['year'].min()), int(df['year'].max()))
)

# Terapkan filter ke dataframe
df_filtered = df[
    (df['region'].isin(selected_regions)) &
    (df['year'] >= selected_years[0]) &
    (df['year'] <= selected_years[1])
]

# ===== Tabs untuk tiap jenis analisis =====
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Tren Tahunan",
    "🏙️ Kota vs Kabupaten",
    "🌧️ Cuaca vs Risiko",
    "🗺️ Profil Cluster",
    "🤖 Prediksi Risiko"
])

# ---------- TAB 1: Tren Tahunan ----------
with tab1:
    st.subheader("Grafik 1 — Tren Tahunan Total Kasus dan Incidence Rate DBD")

    yearly_trend = df_filtered.groupby('year').agg(   # ganti df_filtered -> df_filtered_filtered kalau mau ikut filter sidebar
        total_kasus=('penderita_dbd', 'sum'),
        rata_incidence=('incidence_rate_per_100k', 'mean')
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(11, 5))

    bars = ax1.bar(yearly_trend['year'], yearly_trend['total_kasus'],
                   color='#2980b9', alpha=0.75, width=0.5, label='Total Kasus')
    ax1.set_xlabel('Tahun')
    ax1.set_ylabel('Total Kasus DBD', color='#2980b9')
    ax1.tick_params(axis='y', labelcolor='#2980b9')

    ax2 = ax1.twinx()
    ax2.plot(yearly_trend['year'], yearly_trend['rata_incidence'],
             color='#e74c3c', marker='o', linewidth=2.5, markersize=7, label='Incidence Rate')
    ax2.set_ylabel('Rata-rata Incidence Rate per 100.000', color='#e74c3c')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')

    for bar, val in zip(bars, yearly_trend['total_kasus']):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                 f'{int(val):,}', ha='center', fontsize=8.5, color='#2980b9')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    ax1.set_title('Tren Tahunan Total Kasus dan Incidence Rate DBD')
    ax1.set_xticks(yearly_trend['year'])
    plt.tight_layout()

    st.pyplot(fig)

# ---------- TAB 2: Kota vs Kabupaten ----------
with tab2:
    st.subheader("Grafik 2 — Perbandingan Risiko DBD: Kota vs Kabupaten")

    tipe_list = sorted(df_filtered['region_type'].unique())
    warna_list = ['#e74c3c', '#2980b9', '#2ecc71', '#f39c12']
    palette_tipe = {tipe: warna_list[i % len(warna_list)] for i, tipe in enumerate(tipe_list)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(data=df_filtered, x='region_type', y='incidence_rate_per_100k',
                hue='region_type', palette=palette_tipe, order=tipe_list,
                width=0.5, linewidth=1.5, legend=False,
                flierprops=dict(marker='o', markersize=3, alpha=0.4),
                ax=axes[0])
    axes[0].set_title('Distribusi Incidence Rate per Tipe Wilayah')
    axes[0].set_xlabel('Tipe Wilayah')
    axes[0].set_ylabel('Incidence Rate per 100.000 Penduduk')

    summary = (df_filtered.groupby('region_type')['incidence_rate_per_100k']
               .agg(['mean', 'std'])
               .reindex(tipe_list)
               .reset_index())

    bars2 = axes[1].bar(summary['region_type'], summary['mean'],
                        yerr=summary['std'], capsize=5,
                        color=[palette_tipe[r] for r in summary['region_type']],
                        edgecolor='white', width=0.5, error_kw={'linewidth': 1.5})
    for bar, val in zip(bars2, summary['mean']):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f'{val:.1f}', ha='center', fontsize=10, fontweight='bold')
    axes[1].set_title('Rata-rata Incidence Rate per Tipe Wilayah')
    axes[1].set_xlabel('Tipe Wilayah')
    axes[1].set_ylabel('Rata-rata Incidence Rate per 100.000')

    fig.suptitle('Perbandingan Risiko DBD: Kota vs Kabupaten',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    st.pyplot(fig)

# ---------- TAB 3: Scatter Cuaca vs Risiko ----------
with tab3:
    st.subheader("Grafik 3 — Hubungan Variabel Cuaca terhadap Tingkat Risiko DBD")

    df_viz = df_filtered.copy()
    if 'risk_level' not in df_viz.columns:
        df_viz['risk_level'] = pd.qcut(
            df_viz['incidence_rate_per_100k'], q=3,
            labels=['Rendah', 'Sedang', 'Tinggi']
        )

    risk_palette = {'Rendah': '#2ecc71', 'Sedang': '#f39c12', 'Tinggi': '#e74c3c'}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for level, grp in df_viz.groupby('risk_level'):
        axes[0].scatter(grp['PRECTOTCORR'], grp['incidence_rate_per_100k'],
                        c=risk_palette[level], label=level, alpha=0.5, s=25, edgecolors='none')
    z = np.polyfit(df_viz['PRECTOTCORR'].dropna(),
                   df_viz.loc[df_viz['PRECTOTCORR'].notna(), 'incidence_rate_per_100k'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df_viz['PRECTOTCORR'].min(), df_viz['PRECTOTCORR'].max(), 100)
    axes[0].plot(x_line, p(x_line), 'k--', linewidth=1.5, label='Trendline')
    axes[0].set_title('Curah Hujan vs Incidence Rate')
    axes[0].set_xlabel('Curah Hujan (mm)')
    axes[0].set_ylabel('Incidence Rate per 100.000')
    axes[0].legend(title='Risiko', fontsize=9)

    for level, grp in df_viz.groupby('risk_level'):
        axes[1].scatter(grp['T2M'], grp['incidence_rate_per_100k'],
                        c=risk_palette[level], label=level, alpha=0.5, s=25, edgecolors='none')
    z2 = np.polyfit(df_viz['T2M'].dropna(),
                    df_viz.loc[df_viz['T2M'].notna(), 'incidence_rate_per_100k'], 1)
    p2 = np.poly1d(z2)
    x_line2 = np.linspace(df_viz['T2M'].min(), df_viz['T2M'].max(), 100)
    axes[1].plot(x_line2, p2(x_line2), 'k--', linewidth=1.5, label='Trendline')
    axes[1].set_title('Suhu Rata-rata vs Incidence Rate')
    axes[1].set_xlabel('Suhu Rata-rata (°C)')
    axes[1].set_ylabel('Incidence Rate per 100.000')
    axes[1].legend(title='Risiko', fontsize=9)

    fig.suptitle('Hubungan Variabel Cuaca terhadap Tingkat Risiko DBD',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    st.pyplot(fig)

# ---------- TAB 4: Profil Cluster ----------
with tab4:
    st.subheader("Grafik 4 — Profil Karakteristik Rata-rata Tiap Cluster K-Means")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans

    df_viz4 = df_filtered.copy()
    cluster_features_old = ['incidence_rate_per_100k','PRECTOTCORR','RH2M','T2M',
                             'rainfall_lag_1','humidity_lag_1','weather_multiplier']
    X_old = StandardScaler().fit_transform(df_viz4[cluster_features_old])
    df_viz4['cluster'] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_old)

    cluster_features_vis = ['incidence_rate_per_100k', 'PRECTOTCORR', 'RH2M',
                             'T2M', 'rainfall_lag_1', 'humidity_lag_1']
    label_pendek = {
        'incidence_rate_per_100k': 'Incidence\nRate', 'PRECTOTCORR': 'Curah\nHujan',
        'RH2M': 'Kelembapan', 'T2M': 'Suhu',
        'rainfall_lag_1': 'Hujan\nLag-1', 'humidity_lag_1': 'Lembap\nLag-1',
    }

    profile = df_viz4.groupby('cluster')[cluster_features_vis].mean()
    global_min = df_viz4[cluster_features_vis].min()
    global_max = df_viz4[cluster_features_vis].max()
    profile_norm = ((profile - global_min) / (global_max - global_min)).fillna(0)

    cluster_colors = ['#2980b9', '#f39c12', '#e74c3c']
    x = np.arange(len(cluster_features_vis))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (cl_idx, row) in enumerate(profile_norm.iterrows()):
        ax.bar(x + i * width, row.values, width=width,
               color=cluster_colors[i % len(cluster_colors)],
               label=f'Cluster {cl_idx}', edgecolor='white')

    ax.set_xticks(x + width)
    ax.set_xticklabels([label_pendek[f] for f in cluster_features_vis], fontsize=10)
    ax.set_ylabel('Nilai Ternormalisasi (0–1)')
    ax.set_ylim(0, 1.15)
    ax.set_title('Profil Karakteristik Rata-rata Tiap Cluster K-Means\n(nilai dinormalisasi)')
    ax.legend(title='Cluster', loc='upper right')
    plt.tight_layout()

    st.pyplot(fig)

# ---------- TAB 5: Prediksi Risiko ----------
with tab5:

    st.subheader("Prediksi Risiko DBD")

    PRECTOTCORR = st.number_input("Curah Hujan (PRECTOTCORR)", value=10.0)
    RH2M = st.number_input("Kelembapan (RH2M)", value=80.0)
    T2M = st.number_input("Suhu (T2M)", value=28.0)

    rainfall_lag_1 = st.number_input("Curah Hujan Bulan Sebelumnya", value=10.0)
    rainfall_lag_2 = st.number_input("Curah Hujan 2 Bulan Sebelumnya", value=10.0)

    humidity_lag_1 = st.number_input("Kelembapan Bulan Sebelumnya", value=80.0)

    temperature_lag_1 = st.number_input("Suhu Bulan Sebelumnya", value=28.0)
    temperature_lag_2 = st.number_input("Suhu 2 Bulan Sebelumnya", value=28.0)

    weather_multiplier = st.number_input("Weather Multiplier", value=1.0)
    population_scale = st.number_input("Population Scale", value=1.0)

    if st.button("Prediksi Risiko"):

        input_data = np.array([[
            PRECTOTCORR,
            RH2M,
            T2M,
            rainfall_lag_1,
            rainfall_lag_2,
            humidity_lag_1,
            temperature_lag_1,
            temperature_lag_2,
            weather_multiplier,
            population_scale
        ]])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]

        label_map = {
            0: "🟢 Risiko Rendah",
            1: "🟡 Risiko Sedang",
            2: "🔴 Risiko Tinggi"
        }

        st.success(f"Hasil Prediksi: {label_map[int(prediction)]}")

st.write(f"Menampilkan **{len(df_filtered)}** baris data dari **{len(selected_regions)}** wilayah")