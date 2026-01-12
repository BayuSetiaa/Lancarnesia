import streamlit as st
import cv2
import time
from ultralytics import YOLO
import csv  
import os   
from datetime import datetime 

st.set_page_config(
    page_title="Lancarnesia - Smart Traffic",
    page_icon="🇮🇩",
    layout="wide"
)

st.markdown("""
<style>
    /* Paksa tinggi minimum agar tidak goyang saat text berubah */
    .stAlert { height: 85px; overflow: hidden; } 
    
    .green-light { 
        background-color: #0df033; color: black; padding: 10px; 
        border-radius: 8px; text-align: center; font-weight: bold; 
        font-size: 18px; margin-top: 5px; margin-bottom: 15px;
        border: 2px solid #09a822;
    }
    .red-light { 
        background-color: #ff4b4b; color: white; padding: 10px; 
        border-radius: 8px; text-align: center; font-weight: bold; 
        font-size: 18px; margin-top: 5px; margin-bottom: 15px;
        border: 2px solid #b30000;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL AI ---
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')

model = load_model()

# --- DEFINISI KELAS ---
vehicle_classes = [2, 3, 5, 7] # Mobil, Motor, Bus, Truk

# --- VARIABEL STATE ---
if 'total_savings_idr' not in st.session_state:
    st.session_state['total_savings_idr'] = 0
if 'total_co2_kg' not in st.session_state:
    st.session_state['total_co2_kg'] = 0
if 'last_save_time' not in st.session_state:
    st.session_state['last_save_time'] = 0

# --- FUNGSI LOGGING (AUTO-SAVE KE CSV) ---
LOG_FILE = 'laporan_lancarnesia.csv'

def save_to_csv(fase, total_v, hemat_rp, emisi_kg):
    file_exists = os.path.isfile(LOG_FILE)
    
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(['Timestamp', 'Fase Prioritas', 'Total Kendaraan', 'Estimasi Hemat (Rp)', 'Cegah Emisi (kg)'])
        
        # Tulis datanya
        waktu_sekarang = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([waktu_sekarang, fase, total_v, hemat_rp, f"{emisi_kg:.4f}"])

# --- FUNGSI PROSES ---
def process_frame(frame, model):
    # Resize konsisten agar ringan
    frame = cv2.resize(frame, (480, 270)) 
    
    results = model(frame, conf=0.3, verbose=False)
    result = results[0]
    
    # Reset hitungan per frame
    vehicle_count = {'motor': 0, 'mobil': 0, 'bus_truk': 0}
    density_score = 0 
    
    for box in result.boxes:
        cls_id = int(box.cls[0])
        if cls_id in vehicle_classes:
            if cls_id == 3: 
                vehicle_count['motor'] += 1
                density_score += 1 
            elif cls_id == 2: 
                vehicle_count['mobil'] += 1
                density_score += 2
            elif cls_id in [5, 7]: 
                vehicle_count['bus_truk'] += 1
                density_score += 5 

    annotated_frame = result.plot()
    return annotated_frame, vehicle_count, density_score

# --- HEADER ---
st.title("🇮🇩 LANCARNESIA: Sistem Lalu Lintas Cerdas")
st.caption("Mewujudkan Indonesia Lancar dengan Artificial Intelligence & Computer Vision")

# --- SIDEBAR ---
st.sidebar.header("🔧 Konfigurasi CCTV")
path_video = "CCTV/Lalu_Lintas_Sepi.mp4"
path_video1 = "CCTV/Lalu_Lintas_Ramai1.mp4"
path_video2 = "CCTV/Lalu_Lintas_Ramai2.mp4"
path_video3 = "CCTV/Lalu_Lintas_Ramai3.mp4"

vid_path_1 = st.sidebar.text_input("📹 Jalur 1 (Utara)", path_video1)
vid_path_2 = st.sidebar.text_input("📹 Jalur 2 (Selatan)", path_video2)
vid_path_3 = st.sidebar.text_input("📹 Jalur 3 (Timur)", path_video)
vid_path_4 = st.sidebar.text_input("📹 Jalur 4 (Barat)", path_video3)

st.sidebar.markdown("---")
st.sidebar.header("📂 Manajemen Data")

# Tombol Download Laporan
if os.path.exists(LOG_FILE):
    with open(LOG_FILE, "rb") as f:
        st.sidebar.download_button(
            label="📥 Download Laporan (CSV)",
            data=f,
            file_name="Laporan_Harian_Lancarnesia.csv",
            mime="text/csv"
        )
else:
    st.sidebar.info("Data belum tersedia. Jalankan sistem terlebih dahulu.")

st.sidebar.markdown("---")
start_btn = st.sidebar.button("🚀 AKTIFKAN SISTEM", type="primary")

if start_btn:
    # --- LAYOUT GRID STABIL ---
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ⬆️⬇️ FASE A: Utara - Selatan")
        
        # JALUR 1 (UTARA)
        st.caption("📍 Kamera 1: Utara")
        c1_vid = st.empty()    
        c1_info = st.empty()   
        c1_sig = st.empty()    
        
        st.markdown("---") 
        
        # JALUR 2 (SELATAN)
        st.caption("📍 Kamera 2: Selatan")
        c2_vid = st.empty()
        c2_info = st.empty()
        c2_sig = st.empty()
        
    with col2:
        st.markdown("### ⬅️➡️ FASE B: Timur - Barat")
        
        # JALUR 3 (TIMUR)
        st.caption("📍 Kamera 3: Timur")
        c3_vid = st.empty()
        c3_info = st.empty()
        c3_sig = st.empty()
        
        st.markdown("---")
        
        # JALUR 4 (BARAT)
        st.caption("📍 Kamera 4: Barat")
        c4_vid = st.empty()
        c4_info = st.empty()
        c4_sig = st.empty()

    # --- METRIK GLOBAL ---
    st.divider()
    st.subheader("🌍 Impact Analysis")
    m1, m2, m3, m4 = st.columns(4)
    metric_total = m1.empty()
    metric_phase = m2.empty()
    metric_money = m3.empty()
    metric_co2 = m4.empty()

    # --- INIT VIDEO ---
    caps = [cv2.VideoCapture(p) for p in [vid_path_1, vid_path_2, vid_path_3, vid_path_4]]

    if not all(c.isOpened() for c in caps):
        st.error("❌ Gagal buka video. Cek path file!")
    else:
        while True:
            frames = []
            densities = []
            counts = []
            
            for cap in caps:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                
                f_proc, count, dens = process_frame(frame, model)
                frames.append(f_proc)
                densities.append(dens)
                counts.append(count)

            # --- LOGIKA SMART TRAFFIC ---
            score_NS = densities[0] + densities[1]
            score_EW = densities[2] + densities[3]

            # Batas Waktu
            BATAS_MINIMUM = 10 
            BATAS_MAKSIMUM = 90

            if score_NS >= score_EW:
                # Jika kepadatan sangat rendah (< 2), anggap mode malam/sepi
                if score_NS < 2:
                    durasi = BATAS_MINIMUM
                    ket_tambahan = "(Mode Sepi)"
                else:
                    durasi = min(max(score_NS * 1.5, BATAS_MINIMUM), BATAS_MAKSIMUM)
                    ket_tambahan = ""

                html_NS = f'<div class="green-light">🟢 HIJAU ({int(durasi)}s) <br><span style="font-size:12px">{ket_tambahan}</span></div>'
                html_EW = f'<div class="red-light">🔴 MERAH</div>'
                phase_txt = "UTARA - SELATAN"
            else:
                if score_EW < 2:
                    durasi = BATAS_MINIMUM
                    ket_tambahan = "(Mode Sepi)"
                else:
                    durasi = min(max(score_EW * 1.5, BATAS_MINIMUM), BATAS_MAKSIMUM)
                    ket_tambahan = ""
                    
                html_NS = f'<div class="red-light">🔴 MERAH</div>'
                html_EW = f'<div class="green-light">🟢 HIJAU ({int(durasi)}s) <br><span style="font-size:12px">{ket_tambahan}</span></div>'
                phase_txt = "TIMUR - BARAT"

            # --- UI ---
            def format_detail(c):
                return f"Mobil 🚗: {c['mobil']}  | Motor 🏍️: {c['motor']}  | Bus 🚌: {c['bus_truk']}"

            # Jalur Utara & Selatan
            c1_vid.image(frames[0], channels="BGR", use_container_width=True)
            c1_info.info(format_detail(counts[0]))
            c1_sig.markdown(html_NS, unsafe_allow_html=True)

            c2_vid.image(frames[1], channels="BGR", use_container_width=True)
            c2_info.info(format_detail(counts[1]))
            c2_sig.markdown(html_NS, unsafe_allow_html=True)

            # Jalur Timur & Barat
            c3_vid.image(frames[2], channels="BGR", use_container_width=True)
            c3_info.info(format_detail(counts[2]))
            c3_sig.markdown(html_EW, unsafe_allow_html=True)

            c4_vid.image(frames[3], channels="BGR", use_container_width=True)
            c4_info.info(format_detail(counts[3]))
            c4_sig.markdown(html_EW, unsafe_allow_html=True)

            # --- UPDATE METRIK & AUTO SAVE ---
            total_v = sum([sum(c.values()) for c in counts])
            st.session_state['total_savings_idr'] += (total_v * 10)
            st.session_state['total_co2_kg'] += (total_v * 0.0005)

            metric_total.metric("Total Kendaraan", f"{total_v}")
            metric_phase.metric("Fase Prioritas", phase_txt)
            metric_money.metric("💰 Estimasi Hemat", f"Rp {st.session_state['total_savings_idr']:,.0f}")
            metric_co2.metric("🌱 Emisi Dicegah", f"{st.session_state['total_co2_kg']:.2f} kg")

            # LOGIKA PENYIMPANAN OTOMATIS (Setiap 5 Detik)
            current_time = int(time.time())
            # Cek apakah sudah 5 detik berlalu sejak simpan terakhir
            if current_time % 5 == 0 and current_time != st.session_state['last_save_time']:
                save_to_csv(
                    phase_txt, 
                    total_v, 
                    st.session_state['total_savings_idr'], 
                    st.session_state['total_co2_kg']
                )
                st.session_state['last_save_time'] = current_time 

else:
    st.info("👈 Siap Simulasi? Tekan tombol AKTIFKAN di sidebar.")