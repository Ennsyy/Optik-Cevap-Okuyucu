import csv
import io
import cv2
import numpy as np
import streamlit as st

from src.grader import grade_answers
from src.omr_engine import detect_bubble_grid, read_answers, warp_form

st.set_page_config(page_title="Optik Cevap Okuyucu", layout="wide")
st.title("Optik Cevap Okuyucu")
st.caption("Cevap optiğinden cevap anahtarı otomatik okunur; test optiğine yüklenen form bu anahtara göre puanlanır.")

if "cevap_key" not in st.session_state:
    st.session_state.cevap_key = 0
if "test_key" not in st.session_state:
    st.session_state.test_key = 0

with st.sidebar:
    st.header("Form ve Koordinat Ayarları")
    num_questions = st.number_input("Soru Sayısı", min_value=1, max_value=100, value=10, step=1)
    fill_threshold = st.slider(
        "Minimum Doluluk Eşiği",
        min_value=0.05,
        max_value=0.80,
        value=0.35,
        step=0.01,
    )

    manual_override = st.checkbox("Koordinatları Elle Ayarla", value=False)
    start_x = st.number_input("start_x", min_value=0, max_value=800, value=260, step=1, disabled=not manual_override)
    step_x = st.number_input("step_x", min_value=10, max_value=300, value=87, step=1, disabled=not manual_override)
    start_y = st.number_input("start_y", min_value=0, max_value=1120, value=258, step=1, disabled=not manual_override)
    step_y = st.number_input("step_y", min_value=10, max_value=300, value=74, step=1, disabled=not manual_override)
    sample_radius = st.number_input("sample_radius", min_value=3, max_value=50, value=18, step=1, disabled=not manual_override)

    st.subheader("Puanlama Ayarları")
    points_per_q = st.number_input("Soru Başına Puan", min_value=0.0, value=10.0, step=1.0)
    wrong_penalty = st.number_input("Yanlış Puan Kesintisi", min_value=0.0, value=0.0, step=0.5)


def _decode_image(uploaded) -> np.ndarray | None:
    if uploaded is None:
        return None
    file_bytes = np.asarray(bytearray(uploaded.getvalue()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def _resolve_grid(warped_bgr: np.ndarray, q_count: int) -> tuple[float, float, float, float, int]:
    if not manual_override:
        detected = detect_bubble_grid(warped_bgr, num_questions=q_count, num_options=5)
        if detected is not None:
            return detected
    return float(start_x), float(step_x), float(start_y), float(step_y), int(sample_radius)


# ==========================================
# 1. BÖLÜM: CEVAP OPTİĞİ (CEVAP ANAHTARI FORMU)
# ==========================================
st.divider()
st.header("Cevap Optiği (Cevap Anahtarı)")

c_up, c_btn = st.columns([5, 1])
with c_up:
    uploaded_cevap = st.file_uploader(
        "Cevap Anahtarı Formu Ekle",
        type=["jpg", "jpeg", "png"],
        key=f"cevap_uploader_{st.session_state.cevap_key}",
    )
with c_btn:
    st.write("")
    st.write("")
    if st.button("Cevap Ekranını Temizle", key="btn_clear_cevap"):
        st.session_state.cevap_key += 1
        st.rerun()

extracted_answer_key: dict[int, str] | None = None

if uploaded_cevap is None:
    st.info("Cevap anahtarını otomatik çekmek için yukarıdan cevap optiği formunu ekle.")
else:
    cevap_bgr = _decode_image(uploaded_cevap)
    if cevap_bgr is None:
        st.error("Cevap optiği görseli okunamadı.")
    else:
        try:
            warped_cevap, _ = warp_form(cevap_bgr)
            sx, stx, sy, sty, rad = _resolve_grid(warped_cevap, int(num_questions))
            key_results, annotated_cevap, _ = read_answers(
                warped_cevap,
                num_questions=int(num_questions),
                fill_threshold=float(fill_threshold),
                start_x=int(round(sx)) if manual_override else None,
                step_x=int(round(stx)) if manual_override else None,
                start_y=int(round(sy)) if manual_override else None,
                step_y=int(round(sty)) if manual_override else None,
                sample_radius=rad,
            )
            extracted_answer_key = {
                q: str(info["secilen"]) for q, info in sorted(key_results.items())
            }
        except Exception as exc:
            st.error(f"Cevap optiği işlenirken hata: {exc}")
            key_results, annotated_cevap = None, None

        if key_results is not None and annotated_cevap is not None and extracted_answer_key is not None:
            key_preview = ", ".join(f"{q}:{ans}" for q, ans in extracted_answer_key.items())
            st.success(f"Cevap anahtarı optikten çekildi: {key_preview}")

            col_c_img, col_c_tbl = st.columns([1.0, 1.2])
            with col_c_img:
                st.subheader("Okunan Cevap Optiği")
                st.image(cv2.cvtColor(annotated_cevap, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_c_tbl:
                st.subheader("Çekilen Cevap Anahtarı")
                st.dataframe(
                    [
                        {
                            "soru": q,
                            "dogru_cevap": info["secilen"],
                            "doluluk": info["doluluk"],
                        }
                        for q, info in sorted(key_results.items())
                    ],
                    use_container_width=True,
                )


# ==========================================
# 2. BÖLÜM: TEST OPTİĞİ (ÖĞRENCİ / TEST FORMU)
# ==========================================
st.divider()
st.header("Test Optiği")

t_up, t_btn = st.columns([5, 1])
with t_up:
    uploaded_test = st.file_uploader(
        "Test Optiği İçin Form Ekle",
        type=["jpg", "jpeg", "png"],
        key=f"test_uploader_{st.session_state.test_key}",
    )
with t_btn:
    st.write("")
    st.write("")
    if st.button("Test Ekranını Temizle", key="btn_clear_test"):
        st.session_state.test_key += 1
        st.rerun()

if uploaded_test is None:
    st.info("Değerlendirme yapmak için yukarıdan test optiği formunu ekle.")
else:
    test_bgr = _decode_image(uploaded_test)
    if test_bgr is None:
        st.error("Test optiği görseli okunamadı.")
    else:
        try:
            test_warped, _ = warp_form(test_bgr)
            sx, stx, sy, sty, rad = _resolve_grid(test_warped, int(num_questions))
            test_results, annotated_test, _ = read_answers(
                test_warped,
                num_questions=int(num_questions),
                fill_threshold=float(fill_threshold),
                start_x=int(round(sx)) if manual_override else None,
                step_x=int(round(stx)) if manual_override else None,
                start_y=int(round(sy)) if manual_override else None,
                step_y=int(round(sty)) if manual_override else None,
                sample_radius=rad,
            )
        except Exception as exc:
            st.error(f"Test optiği işlenirken hata: {exc}")
            test_results, annotated_test = None, None

        if test_results is not None and annotated_test is not None:
            if extracted_answer_key is None:
                st.warning("Doğru, yanlış ve boş oranlarını hesaplamak için önce yukarıdaki 'Cevap Optiği' bölümüne cevap anahtarı formunu ekle.")
                d_img, d_tbl = st.columns([1.0, 1.2])
                with d_img:
                    st.subheader("Okunan Test Optiği")
                    st.image(cv2.cvtColor(annotated_test, cv2.COLOR_BGR2RGB), use_container_width=True)
                with d_tbl:
                    st.subheader("Okunan İşaretler")
                    st.dataframe(
                        [
                            {
                                "soru": q,
                                "verilen_cevap": info["secilen"],
                                "doluluk": info["doluluk"],
                            }
                            for q, info in sorted(test_results.items())
                        ],
                        use_container_width=True,
                    )
            else:
                summary = grade_answers(
                    results=test_results,
                    answer_key=extracted_answer_key,
                    points_per_question=float(points_per_q),
                    wrong_penalty=float(wrong_penalty),
                )

                total_q = max(1, int(num_questions))
                dogru_oran = round((summary["dogru"] / total_q) * 100, 1)
                yanlis_oran = round((summary["yanlis"] / total_q) * 100, 1)
                bos_oran = round((summary["bos"] / total_q) * 100, 1)

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Doğru", f"{summary['dogru']} (%{dogru_oran})")
                m2.metric("Yanlış", f"{summary['yanlis']} (%{yanlis_oran})")
                m3.metric("Boş", f"{summary['bos']} (%{bos_oran})")
                m4.metric("Net", summary["net"])
                m5.metric("Puan", f"{summary['puan']} / {summary['maks_puan']}")

                d_img, d_tbl = st.columns([1.0, 1.2])
                with d_img:
                    st.subheader("Okunan Test Optiği")
                    st.image(cv2.cvtColor(annotated_test, cv2.COLOR_BGR2RGB), use_container_width=True)
                with d_tbl:
                    st.subheader("Karşılaştırmalı Sonuçlar")
                    st.dataframe(summary["detaylar"], use_container_width=True)

                    csv_buffer = io.StringIO()
                    writer = csv.DictWriter(
                        csv_buffer,
                        fieldnames=["soru", "verilen", "dogru_cevap", "durum", "doluluk"],
                    )
                    writer.writeheader()
                    writer.writerows(summary["detaylar"])

                    st.download_button(
                        label="Sonuçları CSV İndir",
                        data=csv_buffer.getvalue().encode("utf-8-sig"),
                        file_name="omr_sonuclari.csv",
                        mime="text/csv",
                    )