import os
import html
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from cleaner import DataCleaner
from database import DatabaseManager
from analyzer import StudentAnalyzer
from predictor import StudentPredictor

# =============================================================================
# CẤU HÌNH TRANG
# =============================================================================
st.set_page_config(
    page_title="Quản lý & Phân tích Dữ liệu Học tập Sinh viên",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_DIRTY_FILE = "data/students_dirty.csv"

PAGES = [
    "📊 Tổng quan & Trực quan hóa",
    "🧹 Nhập & Làm sạch Dữ liệu",
    "🗄️ Quản lý Sinh viên (CRUD)",
    "💡 Phân tích Chuyên sâu",
    "🤖 Dự đoán Nguy cơ Học lại (ML)",
]

# Danh mục lựa chọn mặc định (sẽ được bổ sung thêm giá trị thực tế có trong CSDL)
DEFAULT_OPTIONS = {
    "department": ["Business", "CS", "Engineering", "Mathematics"],
    "gender": ["Male", "Female"],
    "extracurricular": ["Yes", "No"],
    "internet_access": ["Yes", "No"],
    "parent_education": ["High School", "Bachelor's", "Master's", "PhD"],
    "family_income": ["Low", "Medium", "High"],
    "grade": ["A", "B", "C", "D", "F"],
}
# Nhãn hiển thị tiếng Việt cho các giá trị phân loại gốc (giá trị lưu DB vẫn giữ nguyên)
VALUE_LABELS_VI = {
    "Yes": "Có", "No": "Không", "Male": "Nam", "Female": "Nữ",
    "Low": "Thấp", "Medium": "Trung bình", "High": "Cao",
    "High School": "THPT", "Bachelor's": "Cử nhân", "Master's": "Thạc sĩ",
    "PhD": "Tiến sĩ", "None": "Không có",
}
# Tên cột tiếng Việt khi hiển thị bảng dữ liệu
COLUMN_LABELS_VI = {
    "student_id": "Mã SV", "first_name": "Tên", "last_name": "Họ", "email": "Email",
    "gender": "Giới tính", "age": "Tuổi", "department": "Khoa", "attendance": "Chuyên cần (%)",
    "midterm_score": "Giữa kỳ", "final_score": "Cuối kỳ", "assignments_avg": "Bài tập",
    "quizzes_avg": "Kiểm tra nhanh", "participation_score": "Tham gia", "projects_score": "Dự án",
    "total_score": "Tổng điểm", "grade": "Xếp loại", "study_hours": "Giờ tự học/tuần",
    "extracurricular": "Ngoại khóa", "internet_access": "Internet", "parent_education": "Học vấn PH",
    "family_income": "Thu nhập GĐ", "stress_level": "Stress", "sleep_hours": "Giờ ngủ",
    "diem_qua_trinh": "Điểm QT", "trang_thai": "Trạng thái", "muc_chuyen_can": "Mức chuyên cần",
    "hieu_suat_hoc_tap": "Hiệu suất", "muc_chuyen_can_": "Mức chuyên cần",
    "So_SV": "Số SV", "Diem_QT_TB": "Điểm QT TB", "Diem_Cuoi_Ky_TB": "Cuối kỳ TB",
    "Ty_Le_Rot_Pct": "Tỷ lệ học lại (%)", "Nhom_No_Luc": "Nhóm nỗ lực", "Gio_Hoc_TB": "Giờ học TB",
    "Hieu_Suat_TB": "Hiệu suất TB", "Gio_Ngu_TB": "Giờ ngủ TB", "Stress_TB": "Stress TB",
    "Tong_SV": "Tổng SV", "Chuyen_Can_TB": "Chuyên cần TB", "Diem_TB": "Điểm TB",
    "Diem_Trung_Vi": "Trung vị", "Do_Lech_Chuan": "Độ lệch chuẩn",
    "Ty_Le_Grade_A_Pct": "Tỷ lệ A (%)", "Ty_Le_Rot_F_Pct": "Tỷ lệ F (%)",
    "Diem_Bai_Tap_TB": "Bài tập TB", "Diem_Du_An_TB": "Dự án TB",
    "Ty_Le_Qua_Mon_Pct": "Tỷ lệ qua môn (%)", "Gio_Tu_Hoc_TB": "Giờ tự học TB",
    "Khoa": "Khoa", "id": "STT", "model_used": "Mô hình", "predicted_status": "Kết quả dự đoán",
    "fail_probability": "Xác suất học lại (%)", "created_at": "Thời điểm",
}

# =============================================================================
# CSS TÙY BIẾN (nhẹ nhàng, tinh tế)
# =============================================================================
st.markdown(
    """
    <style>
    :root {
        --indigo: #4F46E5; --indigo-soft: #EEF2FF; --indigo-dark: #3730A3;
        --teal: #0D9488; --amber: #F59E0B; --coral: #EF4444; --green: #10B981;
        --slate: #64748B; --line: #E2E8F0; --ink: #0F172A;
    }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }

    /* ---------- Sidebar & menu điều hướng ---------- */
    section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
    .brand { display:flex; align-items:center; gap:.7rem; padding:.3rem 0 1rem 0;
             border-bottom:1px solid var(--line); margin-bottom: .9rem; }
    .brand-logo { width:42px; height:42px; border-radius:12px; display:flex; align-items:center;
                  justify-content:center; font-size:1.35rem;
                  background: linear-gradient(135deg, #4F46E5 0%, #0D9488 100%); color:#fff; }
    .brand-title { font-weight:700; font-size:1rem; color:var(--ink); line-height:1.2; }
    .brand-sub { font-size:.78rem; color:var(--slate); }
    .menu-caption { font-size:.72rem; font-weight:600; letter-spacing:.06em; color:#94A3B8;
                    text-transform:uppercase; margin:.2rem 0 .4rem .2rem; }
    section[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
    section[data-testid="stSidebar"] [role="radiogroup"] > label {
        width: 100%; margin: 0; padding: .62rem .8rem; border-radius: 10px;
        cursor: pointer; transition: background .15s ease, box-shadow .15s ease;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: #F1F5F9; }
    section[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display: none; }
    section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
        background: var(--indigo-soft); box-shadow: inset 3px 0 0 var(--indigo);
    }
    section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
        color: var(--indigo-dark); font-weight: 600;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] p { font-size: .93rem; }

    /* ---------- Badge trạng thái kết nối ---------- */
    .status-badge { display:flex; align-items:center; gap:.5rem; padding:.55rem .75rem;
                    border-radius:10px; font-size:.84rem; border:1px solid var(--line); margin:.6rem 0; }
    .status-badge .dot { width:9px; height:9px; border-radius:50%; flex-shrink:0; }
    .status-ok { background:#ECFDF5; color:#065F46; border-color:#A7F3D0; }
    .status-ok .dot { background: var(--green); box-shadow:0 0 0 3px #D1FAE5; }
    .status-empty { background:#FFFBEB; color:#92400E; border-color:#FDE68A; }
    .status-empty .dot { background: var(--amber); box-shadow:0 0 0 3px #FEF3C7; }
    .status-err { background:#FEF2F2; color:#991B1B; border-color:#FECACA; }
    .status-err .dot { background: var(--coral); box-shadow:0 0 0 3px #FEE2E2; }

    /* ---------- Hero header ---------- */
    .hero { padding: 1.35rem 1.6rem; border-radius: 16px; margin-bottom: 1.4rem;
            background: linear-gradient(120deg, #FFFFFF 0%, #EEF2FF 60%, #E0F2F1 100%);
            border: 1px solid var(--line); box-shadow: 0 1px 2px rgba(15,23,42,.04); }
    .hero h1 { font-size: 1.6rem; font-weight: 700; margin: 0 0 .3rem 0; color: var(--ink); padding:0; }
    .hero p { margin: 0; color: var(--slate); font-size: .96rem; }
    .section-title { font-size: 1.08rem; font-weight: 650; color: var(--ink); margin: .2rem 0 .1rem 0; }
    .section-sub { font-size: .86rem; color: var(--slate); margin-bottom: .6rem; }

    /* ---------- Thẻ (card) bo góc + đổ bóng nhẹ ---------- */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[class*="st-key-card_"] {
        border-radius: 12px !important; background: #FFFFFF;
        box-shadow: 0 1px 3px rgba(15,23,42,.06), 0 4px 14px rgba(15,23,42,.04);
    }
    div[class*="st-key-kpi_"] { border-top: 3px solid var(--indigo) !important; }
    div[class*="st-key-kpi_1"] { border-top-color: var(--teal) !important; }
    div[class*="st-key-kpi_2"] { border-top-color: #6366F1 !important; }
    div[class*="st-key-kpi_3"] { border-top-color: var(--amber) !important; }
    div[class*="st-key-kpi_4"] { border-top-color: var(--green) !important; }
    [data-testid="stMetricLabel"] p { color: var(--slate); font-size: .84rem; font-weight: 500; }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 700; font-size: 1.7rem; }

    /* ---------- Thẻ kết quả dự đoán ---------- */
    .pred-card { border-radius: 14px; padding: 1.2rem 1.4rem; color: #fff; margin-bottom: .8rem;
                 box-shadow: 0 6px 18px rgba(15,23,42,.12); }
    .pred-card .label { font-size: .82rem; opacity: .9; text-transform: uppercase; letter-spacing: .05em; }
    .pred-card .value { font-size: 1.75rem; font-weight: 750; margin: .15rem 0 .35rem 0; }
    .pred-card .meta { font-size: .9rem; opacity: .95; }
    .pred-safe { background: linear-gradient(135deg, #10B981, #059669); }
    .pred-warn { background: linear-gradient(135deg, #F59E0B, #D97706); }
    .pred-danger { background: linear-gradient(135deg, #EF4444, #DC2626); }

    .pill { display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.78rem;
            font-weight:600; background: var(--indigo-soft); color: var(--indigo-dark); }
    .stTabs [data-baseweb="tab-list"] { gap: .3rem; }
    .stTabs [data-baseweb="tab"] { padding: .4rem .9rem; border-radius: 8px 8px 0 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# TRẠNG THÁI PHIÊN & TIỆN ÍCH GIAO DIỆN
# =============================================================================
st.session_state.setdefault("data_version", 0)
st.session_state.setdefault("clean_report", None)
st.session_state.setdefault("clean_preview", None)
st.session_state.setdefault("last_prediction", None)


def invalidate_caches() -> None:
    """Xóa cache dữ liệu & mô hình mỗi khi dữ liệu MySQL thay đổi (Upload, Thêm, Sửa, Xóa, Reset)."""
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state["data_version"] += 1


def flash(kind: str, message: str) -> None:
    """Lưu thông báo để hiển thị sau khi trang được tải lại (st.rerun)."""
    st.session_state["flash"] = (kind, message)


def show_flash() -> None:
    item = st.session_state.pop("flash", None)
    if item:
        kind, message = item
        getattr(st, kind)(message)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def card(key: str):
    """Container có viền, bo góc 12px, đổ bóng nhẹ (style qua class st-key-card_*)."""
    return st.container(border=True, key=f"card_{key}")


def show_fig(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def vi_df(df: pd.DataFrame) -> pd.DataFrame:
    """Đổi tên cột sang tiếng Việt khi hiển thị."""
    return df.rename(columns={c: COLUMN_LABELS_VI.get(c, c) for c in df.columns})


def vi_label(value) -> str:
    return VALUE_LABELS_VI.get(str(value), str(value))


def options_for(df: pd.DataFrame, col: str) -> list:
    """Danh sách lựa chọn = giá trị mặc định ∪ giá trị thực tế trong CSDL."""
    opts = list(DEFAULT_OPTIONS.get(col, []))
    if df is not None and not df.empty and col in df.columns:
        for v in sorted(df[col].dropna().astype(str).unique()):
            if v not in opts:
                opts.append(v)
    return opts


def select_index(options: list, value) -> int:
    value = None if value is None else str(value)
    if value is not None and value not in options:
        options.append(value)
    return options.index(value) if value in options else 0


def clamp(v, lo, hi):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return lo


def require_data(df: pd.DataFrame, connected: bool, error: str) -> bool:
    if not connected:
        st.error(f"🔌 Không thể kết nối MySQL: {error}\n\nHãy mở mục **🔌 Cài đặt MySQL** ở cuối thanh bên để kiểm tra lại.")
        return False
    if df.empty:
        st.warning("📭 CSDL hiện chưa có dữ liệu sinh viên. Vào trang **🧹 Nhập & Làm sạch Dữ liệu** để nạp file CSV.")
        return False
    return True


# =============================================================================
# SIDEBAR: THƯƠNG HIỆU + MENU ĐIỀU HƯỚNG + CÀI ĐẶT MYSQL
# =============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">🎓</div>
            <div><div class="brand-title">Student Analytics</div>
            <div class="brand-sub">Quản lý & Phân tích học tập</div></div>
        </div>
        <div class="menu-caption">Điều hướng</div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Điều hướng", PAGES, key="nav", label_visibility="collapsed")

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    status_slot = st.container()

    with st.expander("🔌 Cài đặt MySQL", expanded=False):
        db_host = st.text_input("Máy chủ (Host)", value="localhost")
        db_port = st.number_input("Cổng (Port)", value=3306, min_value=1, max_value=65535, step=1)
        db_user = st.text_input("Tài khoản (User)", value="root")
        db_pass = st.text_input("Mật khẩu", value="123456", type="password")
        db_name = st.text_input("Tên cơ sở dữ liệu", value="quan_ly_sinh_vien")
        st.divider()
        include_history = st.checkbox("Xóa cả lịch sử dự đoán", value=False)
        reset_clicked = st.button("🗑️ Reset CSDL", width="stretch", type="secondary")

# Khởi tạo đối tượng quản lý CSDL
db = None
db_error = ""
connected = False
n_students = 0
try:
    db = DatabaseManager(host=db_host, user=db_user, password=db_pass, database=db_name, port=int(db_port))
    db.init_database()
    n_students = db.count_students()
    connected = True
except Exception as e:  # noqa: BLE001 - hiển thị mọi lỗi kết nối cho người dùng
    db_error = str(e)

db_key = f"{db_user}@{db_host}:{db_port}/{db_name}"

if reset_clicked:
    if not connected:
        st.sidebar.error("Chưa kết nối được MySQL nên không thể reset.")
    else:
        try:
            if include_history:
                db.reset_database()
            else:
                db.clear_all_data(include_history=False)
            invalidate_caches()
            st.session_state["clean_report"] = None
            st.session_state["clean_preview"] = None
            flash("success", "🗑️ Đã reset CSDL: xóa trắng dữ liệu sinh viên" + (" và lịch sử dự đoán." if include_history else "."))
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Lỗi reset: {e}")

with status_slot:
    if not connected:
        badge = '<div class="status-badge status-err"><span class="dot"></span>Chưa kết nối MySQL</div>'
    elif n_students == 0:
        badge = '<div class="status-badge status-empty"><span class="dot"></span>Đã kết nối · Chưa có dữ liệu</div>'
    else:
        badge = (
            f'<div class="status-badge status-ok"><span class="dot"></span>'
            f'Đã kết nối · <b>{n_students:,}</b>&nbsp;sinh viên</div>'
        )
    st.markdown(badge, unsafe_allow_html=True)


# =============================================================================
# TẢI DỮ LIỆU & HUẤN LUYỆN MÔ HÌNH (CÓ CACHE)
# =============================================================================
@st.cache_data(show_spinner="Đang tải dữ liệu từ MySQL...")
def load_students(_db: DatabaseManager, key: str, version: int) -> pd.DataFrame:
    """Đọc dữ liệu JOIN 3 bảng; cache theo (kết nối, phiên bản dữ liệu)."""
    return _db.fetch_all_dataframe()


@st.cache_resource(show_spinner="🤖 Đang huấn luyện và so sánh 3 mô hình...")
def get_predictor(_df: pd.DataFrame, key: str, n_rows: int, version: int) -> StudentPredictor:
    """Huấn luyện StudentPredictor; khóa cache gồm kết nối, số dòng và phiên bản dữ liệu."""
    predictor = StudentPredictor(test_size=0.2, random_state=42)
    predictor.train(_df)
    return predictor


df_db = pd.DataFrame()
if connected and n_students > 0:
    try:
        df_db = load_students(db, db_key, st.session_state["data_version"])
    except Exception as e:  # noqa: BLE001
        connected, db_error = False, str(e)

participation_scale = (
    DataCleaner.detect_participation_scale(df_db["participation_score"]) if not df_db.empty else 100.0
)

show_flash()


# =============================================================================
# FORM NHẬP THÔNG TIN SINH VIÊN (dùng chung cho Thêm / Sửa)
# =============================================================================
def student_form(form_key: str, defaults: dict = None, lock_id: bool = False, submit_label: str = "Lưu"):
    """Vẽ form nhập đủ 23 trường của 1 sinh viên; trả về dict dữ liệu khi người dùng bấm lưu."""
    d = defaults or {}
    with st.form(form_key, border=False):
        st.markdown("**👤 Thông tin cá nhân**")
        c1, c2, c3, c4 = st.columns(4)
        student_id = c1.text_input("Mã sinh viên *", value=str(d.get("student_id", "")), disabled=lock_id)
        last_name = c2.text_input("Họ", value=str(d.get("last_name", "")))
        first_name = c3.text_input("Tên", value=str(d.get("first_name", "")))
        email = c4.text_input("Email", value=str(d.get("email", "")))
        c1, c2, c3, c4 = st.columns(4)
        g_opts = options_for(df_db, "gender")
        gender = c1.selectbox("Giới tính", g_opts, index=select_index(g_opts, d.get("gender")), format_func=vi_label)
        age = c2.number_input("Tuổi", 17, 60, int(clamp(d.get("age", 20), 17, 60)), step=1)
        dep_opts = options_for(df_db, "department")
        department = c3.selectbox("Khoa", dep_opts, index=select_index(dep_opts, d.get("department")))
        gr_opts = list(DEFAULT_OPTIONS["grade"])
        grade = c4.selectbox("Xếp loại (Grade)", gr_opts, index=select_index(gr_opts, d.get("grade", "C")))

        st.markdown("**📚 Kết quả học tập**")
        c1, c2, c3, c4 = st.columns(4)
        attendance = c1.number_input("Chuyên cần (%)", 0.0, 100.0, clamp(d.get("attendance", 80.0), 0, 100), step=0.5)
        midterm = c2.number_input("Điểm giữa kỳ", 0.0, 100.0, clamp(d.get("midterm_score", 70.0), 0, 100), step=0.5)
        final = c3.number_input("Điểm cuối kỳ", 0.0, 100.0, clamp(d.get("final_score", 70.0), 0, 100), step=0.5)
        total = c4.number_input("Tổng điểm", 0.0, 100.0, clamp(d.get("total_score", 70.0), 0, 100), step=0.5)
        c1, c2, c3, c4 = st.columns(4)
        assignments = c1.number_input("Điểm bài tập", 0.0, 100.0, clamp(d.get("assignments_avg", 75.0), 0, 100), step=0.5)
        quizzes = c2.number_input("Điểm kiểm tra nhanh", 0.0, 100.0, clamp(d.get("quizzes_avg", 75.0), 0, 100), step=0.5)
        projects = c3.number_input("Điểm dự án", 0.0, 100.0, clamp(d.get("projects_score", 75.0), 0, 100), step=0.5)
        participation = c4.number_input(
            f"Điểm tham gia (thang {participation_scale:g})", 0.0, float(participation_scale),
            clamp(d.get("participation_score", participation_scale / 2), 0, participation_scale),
            step=0.1 if participation_scale <= 10 else 0.5,
        )

        st.markdown("**🌙 Hành vi & Hoàn cảnh**")
        c1, c2, c3, c4 = st.columns(4)
        study_hours = c1.number_input("Giờ tự học/tuần", 0.0, 168.0, clamp(d.get("study_hours", 15.0), 0, 168), step=0.5)
        sleep_hours = c2.number_input("Giờ ngủ/đêm", 2.0, 16.0, clamp(d.get("sleep_hours", 7.0), 2, 16), step=0.1)
        stress = c3.slider("Mức độ căng thẳng (1–10)", 1, 10, int(clamp(d.get("stress_level", 5), 1, 10)))
        ex_opts = options_for(df_db, "extracurricular")
        extracurricular = c4.selectbox(
            "Hoạt động ngoại khóa", ex_opts, index=select_index(ex_opts, d.get("extracurricular")), format_func=vi_label
        )
        c1, c2, c3, _ = st.columns(4)
        net_opts = options_for(df_db, "internet_access")
        internet = c1.selectbox(
            "Internet tại nhà", net_opts, index=select_index(net_opts, d.get("internet_access")), format_func=vi_label
        )
        edu_opts = options_for(df_db, "parent_education")
        parent_edu = c2.selectbox(
            "Học vấn phụ huynh", edu_opts, index=select_index(edu_opts, d.get("parent_education")), format_func=vi_label
        )
        inc_opts = options_for(df_db, "family_income")
        income = c3.selectbox(
            "Thu nhập gia đình", inc_opts, index=select_index(inc_opts, d.get("family_income")), format_func=vi_label
        )

        submitted = st.form_submit_button(submit_label, type="primary")

    if not submitted:
        return None
    return {
        "student_id": d.get("student_id", "") if lock_id else student_id,
        "first_name": first_name, "last_name": last_name, "email": email,
        "gender": gender, "age": age, "department": department,
        "attendance": attendance, "midterm_score": midterm, "final_score": final,
        "assignments_avg": assignments, "quizzes_avg": quizzes,
        "participation_score": participation, "projects_score": projects,
        "total_score": total, "grade": grade, "study_hours": study_hours,
        "extracurricular": extracurricular, "internet_access": internet,
        "parent_education": parent_edu, "family_income": income,
        "stress_level": stress, "sleep_hours": sleep_hours,
    }


# =============================================================================
# TRANG 1: TỔNG QUAN & TRỰC QUAN HÓA
# =============================================================================
def page_overview():
    hero(
        "📊 Tổng quan & Trực quan hóa",
        "Bức tranh toàn cảnh kết quả học tập: chỉ số thống kê cốt lõi và 4 biểu đồ khám phá dữ liệu (EDA).",
    )
    if not require_data(df_db, connected, db_error):
        return

    analyzer = StudentAnalyzer(df_db)
    m = analyzer.get_overall_metrics()

    kpis = [
        ("Tổng số sinh viên", f"{m['tong_sv']:,}", f"{m['so_khoa']} khoa", "off"),
        ("Điểm QT trung bình", f"{m['diem_tb']:.2f}", None, "off"),
        ("Trung vị (Median)", f"{m['diem_trung_vi']:.2f}", None, "off"),
        ("Độ lệch chuẩn", f"{m['do_lech_chuan']:.2f}", None, "off"),
        ("Tỷ lệ qua môn", f"{m['ty_le_qua_mon']:.2f}%", f"-{m['so_sv_hoc_lai']:,} SV học lại", "normal"),
    ]
    cols = st.columns(5)
    for i, (col, (label, value, delta, dcolor)) in enumerate(zip(cols, kpis)):
        with col:
            with st.container(border=True, key=f"kpi_{i}"):
                st.metric(label, value, delta=delta, delta_color=dcolor)

    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    charts = [
        (analyzer.plot_1_grade_by_department, analyzer.describe_chart_1),
        (analyzer.plot_2_score_distribution, analyzer.describe_chart_2),
        (analyzer.plot_3_boxplot_attendance, analyzer.describe_chart_3),
        (analyzer.plot_4_correlation_heatmap, analyzer.describe_chart_4),
    ]
    for row in range(2):
        c1, c2 = st.columns(2, gap="medium")
        for col, idx in ((c1, row * 2), (c2, row * 2 + 1)):
            plot_fn, desc_fn = charts[idx]
            with col:
                with card(f"chart_{idx}"):
                    show_fig(plot_fn())
                    st.caption(f"💬 {desc_fn()}")

    with card("dept_summary"):
        section("🏫 Tổng hợp theo Khoa", "Truy vấn SQL thuần: INNER JOIN 3 bảng + GROUP BY + AVG / STDDEV_SAMP / CASE WHEN.")
        st.dataframe(vi_df(db.get_department_summary_sql()), hide_index=True, width="stretch")


# =============================================================================
# TRANG 2: NHẬP & LÀM SẠCH DỮ LIỆU
# =============================================================================
def page_cleaning():
    hero(
        "🧹 Nhập & Làm sạch Dữ liệu",
        "Tải file CSV thô, chạy quy trình 5 bước làm sạch và đồng bộ vào 3 bảng MySQL trong một transaction.",
    )
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        with card("upload"):
            section("📂 Nguồn dữ liệu", "Hỗ trợ tự động nhận diện dấu phân cách ',' hoặc ';'.")
            uploaded = st.file_uploader("Chọn file CSV", type=["csv"], label_visibility="collapsed")
            use_sample = False
            if uploaded is None and os.path.exists(SAMPLE_DIRTY_FILE):
                use_sample = st.toggle(f"Dùng file mẫu `{SAMPLE_DIRTY_FILE}`", value=False)
    with right:
        with card("theory"):
            section("📘 Quy trình 5 bước xử lý dữ liệu thô")
            st.markdown(
                """
1. **Thu thập & Kiểm tra cấu trúc** — nhận diện dấu phân cách, đối chiếu bộ 23 cột bắt buộc.
2. **Chuẩn hóa chuỗi & Đơn vị đo** — bỏ khoảng trắng, thống nhất hoa/thường; tách `%`, `h`, `giờ`, đổi `,` → `.`.
3. **Khóa chính & Trùng lặp** — xóa dòng thiếu `Student_ID`/`Grade`, lọc trùng mã (`keep='last'`).
4. **Nhiễu & Ngoại lai** — kiểm tra miền nghiệp vụ (điểm `[0, 100]`, `Participation_Score` theo thang thực tế `[0, 10]` hoặc `[0, 100]`, tuổi `[17, 60]`, giờ học `[0, 168]`) và cắt ngưỡng **IQR**.
5. **Điền khuyết & Tạo đặc trưng** — điểm thành phần trống → `0`; hành vi trống → **Median theo khoa**; tạo `Diem_Qua_Trinh`, `Trang_Thai`, `Muc_Chuyen_Can`, `Hieu_Suat_Hoc_Tap`.
                """
            )

    source = uploaded if uploaded is not None else (SAMPLE_DIRTY_FILE if use_sample else None)
    if source is None:
        st.info("👆 Hãy tải lên file CSV thô (ví dụ `data/students_dirty.csv`) hoặc bật tùy chọn dùng file mẫu.")
    else:
        with card("raw_preview"):
            section("👀 Xem trước 10 dòng dữ liệu thô")
            try:
                if hasattr(source, "seek"):
                    source.seek(0)
                raw_preview = pd.read_csv(source, sep=None, engine="python", nrows=10)
                st.dataframe(raw_preview, width="stretch", hide_index=True)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Không thể xem trước bản thô: {e}")

            if st.button("🚀 Làm sạch & Lưu vào MySQL", type="primary", disabled=not connected):
                with st.spinner("Đang làm sạch dữ liệu, khởi tạo đối tượng OOP và nạp vào MySQL..."):
                    try:
                        if hasattr(source, "seek"):
                            source.seek(0)
                        cleaner = DataCleaner()
                        clean_df = cleaner.process(source)
                        students = cleaner.to_student_objects(clean_df)
                        inserted = db.save_students(students)
                        invalidate_caches()
                        st.session_state["clean_report"] = cleaner.report
                        st.session_state["clean_preview"] = clean_df.head(10)
                        flash("success", f"✅ Đã làm sạch và lưu **{inserted:,} sinh viên** vào 3 bảng MySQL.")
                        st.rerun()
                    except Exception as e:  # noqa: BLE001
                        st.error(f"❌ Có lỗi xảy ra trong quá trình xử lý: {e}")
            if not connected:
                st.caption("⚠️ Cần kết nối MySQL để lưu dữ liệu.")

    r = st.session_state.get("clean_report")
    if r:
        with card("audit"):
            section("📋 Biên bản làm sạch (Audit Report) — Trước & Sau")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Số dòng thô ban đầu", f"{r['rows_initial']:,}")
            c2.metric("Số dòng sạch cuối cùng", f"{r['rows_final']:,}", delta=f"{r['rows_final'] - r['rows_initial']:,} dòng")
            c3.metric("Giá trị nhiễu/ngoại lai đã xử lý", f"{r['outliers_handled']:,}")
            c4.metric("Thang đo Participation", f"[0, {r['participation_scale']:g}]")

            compare = pd.DataFrame(
                [
                    ["Số dòng dữ liệu", r["rows_initial"], r["rows_final"]],
                    ["Ô trống (NaN)", r["nan_before"], r["nan_after"]],
                    ["Dòng trùng lặp hoàn toàn", r["dup_rows_before"], 0],
                    ["Mã sinh viên bị trùng", r["dup_id_before"], r["dup_id_after"]],
                    ["Giá trị ngoại lai / sai miền", r["outliers_handled"], 0],
                ],
                columns=["Chỉ tiêu", "Trước làm sạch", "Sau làm sạch"],
            )
            actions = pd.DataFrame(
                [
                    ["Xóa dòng thiếu/sai Mã SV hoặc Grade", r["rows_dropped_invalid_key"]],
                    ["Loại bỏ dòng trùng Mã SV", r["rows_dropped_duplicate"]],
                    ["Điền 0 cho điểm thành phần trống", r["nan_filled_zero"]],
                    ["Điền Median theo khoa cho chỉ số hành vi", r["nan_filled_median"]],
                    ["Điền Mode cho cột phân loại", r.get("nan_filled_mode", 0)],
                ],
                columns=["Thao tác xử lý", "Số lượng"],
            )
            a, b = st.columns(2, gap="medium")
            a.dataframe(compare, hide_index=True, width="stretch")
            b.dataframe(actions, hide_index=True, width="stretch")

        preview = st.session_state.get("clean_preview")
        if preview is not None:
            with card("clean_preview"):
                section("✨ 10 dòng dữ liệu sau khi làm sạch & tạo đặc trưng")
                st.dataframe(preview, hide_index=True, width="stretch")


# =============================================================================
# TRANG 3: QUẢN LÝ SINH VIÊN (CRUD)
# =============================================================================
def page_crud():
    hero(
        "🗄️ Quản lý Sinh viên (CRUD)",
        "Tra cứu bằng SQL thuần, thêm / sửa / xóa trực tiếp và đồng bộ ngay với 3 bảng MySQL.",
    )
    if not connected:
        require_data(df_db, connected, db_error)
        return

    tab_search, tab_add, tab_edit, tab_delete, tab_export = st.tabs(
        ["🔍 Tra cứu", "➕ Thêm mới", "✏️ Cập nhật", "🗑️ Xóa", "⬇️ Xuất dữ liệu"]
    )

    with tab_search:
        if df_db.empty:
            st.info("CSDL chưa có sinh viên nào.")
        else:
            with card("search"):
                f1, f2, f3, f4 = st.columns([2.2, 1, 1, 0.8])
                kw = f1.text_input("Tìm theo Mã SV hoặc Họ tên", placeholder="Ví dụ: S1001, Liam, Emma...")
                dept = f2.selectbox("Khoa", ["Tất cả"] + options_for(df_db, "department"))
                status = f3.selectbox("Trạng thái", ["Tất cả", "Đạt", "Học lại"])
                limit = f4.selectbox("Số dòng", [50, 100, 300, 1000], index=2)
                result = db.search_students(keyword=kw, department=dept, trang_thai=status, limit=limit)
                st.caption(f"Tìm thấy **{len(result):,}** kết quả (sắp xếp theo Điểm QT giảm dần, tối đa {limit} dòng).")
                st.dataframe(vi_df(result), hide_index=True, width="stretch", height=420)

    with tab_add:
        with card("add"):
            section("➕ Thêm sinh viên mới", "4 đặc trưng (Điểm QT, Trạng thái, Mức chuyên cần, Hiệu suất) được tính tự động.")
            data = student_form("form_add", submit_label="➕ Thêm sinh viên")
            if data:
                try:
                    student = DataCleaner.build_student(data, participation_scale)
                    db.add_student(student)
                    invalidate_caches()
                    flash("success", f"✅ Đã thêm sinh viên **{student.student_id}** (Điểm QT: {student.diem_qua_trinh}, {student.trang_thai}).")
                    st.rerun()
                except (ValueError, RuntimeError) as e:
                    st.error(str(e))

    with tab_edit:
        with card("edit"):
            section("✏️ Cập nhật thông tin sinh viên")
            if df_db.empty:
                st.info("CSDL chưa có sinh viên nào để cập nhật.")
            else:
                sid = st.selectbox(
                    "Chọn sinh viên cần sửa", df_db["student_id"].tolist(), index=None,
                    placeholder="Gõ để tìm mã sinh viên...", key="edit_select",
                )
                if sid:
                    current = db.get_student_by_id(sid)
                    if current is None:
                        st.warning("Không tìm thấy sinh viên này (có thể đã bị xóa).")
                    else:
                        data = student_form(f"form_edit_{sid}", current.to_dict(), lock_id=True, submit_label="💾 Lưu thay đổi")
                        if data:
                            try:
                                student = DataCleaner.build_student(data, participation_scale)
                                db.update_student(student)
                                invalidate_caches()
                                flash("success", f"✅ Đã cập nhật sinh viên **{student.student_id}** trên cả 3 bảng.")
                                st.rerun()
                            except (ValueError, RuntimeError) as e:
                                st.error(str(e))

    with tab_delete:
        with card("delete"):
            section("🗑️ Xóa sinh viên", "Xóa ở bảng `students` sẽ tự động xóa bản ghi liên quan nhờ ON DELETE CASCADE.")
            if df_db.empty:
                st.info("CSDL chưa có sinh viên nào để xóa.")
            else:
                sid = st.selectbox(
                    "Chọn sinh viên cần xóa", df_db["student_id"].tolist(), index=None,
                    placeholder="Gõ để tìm mã sinh viên...", key="delete_select",
                )
                if sid:
                    s = db.get_student_by_id(sid)
                    if s:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Họ tên", f"{s.last_name} {s.first_name}")
                        c2.metric("Khoa", s.department)
                        c3.metric("Điểm QT", f"{s.diem_qua_trinh:.2f}")
                        c4.metric("Trạng thái", s.trang_thai)
                        confirm = st.checkbox(f"Tôi xác nhận muốn xóa vĩnh viễn sinh viên {sid}")
                        if st.button("🗑️ Xóa sinh viên", type="primary", disabled=not confirm):
                            try:
                                if db.delete_student(sid):
                                    invalidate_caches()
                                    flash("success", f"🗑️ Đã xóa sinh viên **{sid}**.")
                                    st.rerun()
                                else:
                                    st.warning("Không có bản ghi nào bị xóa.")
                            except RuntimeError as e:
                                st.error(str(e))

    with tab_export:
        with card("export"):
            section("⬇️ Xuất dữ liệu sạch kèm đặc trưng mới")
            if df_db.empty:
                st.info("Chưa có dữ liệu để xuất.")
            else:
                exp = StudentAnalyzer(df_db)
                c1, c2 = st.columns(2)
                c1.download_button(
                    "📄 Tải file CSV", exp.export_to_csv_bytes(), "students_clean_analyzed.csv",
                    "text/csv", width="stretch",
                )
                c2.download_button(
                    "📦 Tải file JSON", exp.export_to_json_bytes(), "students_clean_analyzed.json",
                    "application/json", width="stretch",
                )
                st.caption(f"Gồm {len(df_db):,} sinh viên × {df_db.shape[1]} cột (JOIN từ 3 bảng).")


# =============================================================================
# TRANG 4: PHÂN TÍCH CHUYÊN SÂU
# =============================================================================
def page_analysis():
    hero(
        "💡 Phân tích Chuyên sâu",
        "4 chuyên đề giải quyết vấn đề thực tế — mọi nhận xét được tính động từ dữ liệu hiện tại.",
    )
    if not require_data(df_db, connected, db_error):
        return
    analyzer = StudentAnalyzer(df_db)

    with card("topic1"):
        section("🚨 Chuyên đề 1: Cảnh báo sớm sinh viên nguy cơ rớt môn", "Tỷ lệ học lại theo 3 nhóm mức chuyên cần.")
        ew = analyzer.analyze_early_warning()
        st.dataframe(vi_df(ew), hide_index=True, width="stretch")
        st.info(analyzer.insight_early_warning(ew))

        st.markdown("**🎚️ Bộ lọc vùng báo động đỏ (SQL)**")
        c1, c2 = st.columns(2)
        att_th = c1.slider("Ngưỡng chuyên cần tối thiểu (%)", 50, 90, 70)
        mid_th = c2.slider("Ngưỡng điểm giữa kỳ tối thiểu", 30, 80, 55)
        at_risk = db.get_at_risk_students_sql(att_threshold=float(att_th), midterm_threshold=float(mid_th))
        if at_risk.empty:
            st.success(f"Không có sinh viên nào có chuyên cần < {att_th}% và điểm giữa kỳ < {mid_th}.")
        else:
            fail_rate = 100.0 * (at_risk["trang_thai"] == "Học lại").mean()
            st.warning(
                f"Phát hiện **{len(at_risk):,} sinh viên** ({100.0 * len(at_risk) / len(df_db):.1f}% tổng số) thuộc vùng báo động đỏ "
                f"(Chuyên cần < {att_th}% và Giữa kỳ < {mid_th}); tỷ lệ học lại thực tế trong nhóm này: **{fail_rate:.2f}%**."
            )
            with st.expander("Xem danh sách sinh viên cần cố vấn học tập nhắc nhở ngay"):
                st.dataframe(vi_df(at_risk), hide_index=True, width="stretch")
                st.download_button(
                    "⬇️ Tải danh sách (CSV)", at_risk.to_csv(index=False).encode("utf-8-sig"),
                    "canh_bao_som.csv", "text/csv",
                )

    with card("topic2"):
        section("⚡ Chuyên đề 2: Ma trận 'Nỗ lực – Kiệt sức'", "Phân 4 nhóm theo trung vị Giờ tự học × Điểm quá trình.")
        eb = analyzer.analyze_effort_burnout_matrix()
        st.dataframe(vi_df(eb), hide_index=True, width="stretch")
        st.info(analyzer.insight_effort_burnout(eb))

    with card("topic3"):
        section("⚖️ Chuyên đề 3: Công bằng & cấu trúc điểm giữa các Khoa", "So sánh nỗ lực đầu vào với kết quả đầu ra.")
        df3 = analyzer.analyze_department_fairness()
        st.dataframe(vi_df(df3.rename(columns={"department": "Khoa"})), hide_index=True, width="stretch")
        st.info(analyzer.insight_department_fairness(df3))

    with card("topic4"):
        section("🌐 Chuyên đề 4: Tác động của điều kiện ngoại cảnh", "Internet tại nhà × Thu nhập gia đình.")
        df4 = analyzer.analyze_external_factors()
        show4 = df4.copy()
        show4["internet_access"] = show4["internet_access"].map(vi_label)
        show4["family_income"] = show4["family_income"].map(vi_label)
        st.dataframe(vi_df(show4), hide_index=True, width="stretch")
        st.info(analyzer.insight_external_factors(df4))


# =============================================================================
# TRANG 5: DỰ ĐOÁN NGUY CƠ HỌC LẠI (MACHINE LEARNING)
# =============================================================================
RISK_STYLE = {
    "An toàn": ("pred-safe", "✅", "An toàn"),
    "Trung bình": ("pred-warn", "⚠️", "Cần lưu ý"),
    "Nguy cơ cao": ("pred-danger", "🚨", "Nguy cơ học lại cao"),
}


def render_prediction(result: dict) -> None:
    css, icon, text = RISK_STYLE[result["risk_level"]]
    st.markdown(
        f"""
        <div class="pred-card {css}">
            <div class="label">Kết quả dự đoán</div>
            <div class="value">{icon} {html.escape(result['label'])}</div>
            <div class="meta">Mức cảnh báo: <b>{text}</b> · Xác suất học lại: <b>{result['fail_probability']:.2f}%</b>
            · Mô hình: {html.escape(result['model_used'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    p = max(0.0, min(1.0, result["fail_probability"] / 100.0))
    st.progress(p, text=f"Xác suất rủi ro học lại: {result['fail_probability']:.2f}%")


def page_ml():
    hero(
        "🤖 Dự đoán Nguy cơ Học lại (ML)",
        "So sánh 3 mô hình phân loại chỉ dùng điểm quá trình + thông số phụ (chống rò rỉ dữ liệu), "
        "giải thích yếu tố ảnh hưởng và mô phỏng What-if.",
    )
    if not require_data(df_db, connected, db_error):
        return
    try:
        predictor = get_predictor(df_db, db_key, len(df_db), st.session_state["data_version"])
    except ValueError as e:
        st.warning(f"⚠️ {e}")
        return

    comp = predictor.get_comparison_table()
    best = predictor.best_model_name
    n_fail = predictor.class_distribution.get("Học lại", 0)
    total = sum(predictor.class_distribution.values())

    cols = st.columns(4)
    kpis = [
        ("Tập huấn luyện / kiểm thử", f"{predictor.n_train:,} / {predictor.n_test:,}"),
        ("Tỷ lệ lớp 'Học lại'", f"{100.0 * n_fail / total:.2f}%"),
        ("Mô hình tốt nhất (F1)", best),
        ("F1-Score (Học lại)", f"{comp.loc[best, 'F1-Score (Học lại)']:.4f}"),
    ]
    for i, (col, (label, value)) in enumerate(zip(cols, kpis)):
        with col:
            with st.container(border=True, key=f"kpi_{i + 1}_ml"):
                st.metric(label, value)

    with card("ml_compare"):
        section(
            "📈 So sánh 3 mô hình trên tập kiểm thử (20%)",
            "Chia 80/20 có phân tầng (stratify), Pipeline gồm StandardScaler + OneHotEncoder, class_weight='balanced'.",
        )
        st.dataframe(
            comp.style.format("{:.4f}").highlight_max(
                axis=0, props="background-color:#EEF2FF;color:#3730A3;font-weight:600;"
            ),
            width="stretch",
        )
        with st.expander("🛡️ Danh sách đặc trưng sử dụng & các cột bị loại để chống rò rỉ dữ liệu"):
            st.markdown(
                f"- **Biến số:** `{', '.join(StudentPredictor.NUMERIC_FEATURES)}`\n"
                f"- **Biến phân loại:** `{', '.join(StudentPredictor.CATEGORICAL_FEATURES)}`\n"
                f"- **Đã loại bỏ:** `{', '.join(StudentPredictor.LEAKAGE_COLUMNS)}`"
            )

    model_names = list(comp.index)
    chosen = st.radio(
        "Chọn mô hình để xem chi tiết & dự đoán",
        model_names,
        index=model_names.index(best),
        horizontal=True,
        format_func=lambda n: f"⭐ {n}" if n == best else n,
    )
    mrow = comp.loc[chosen]

    c1, c2 = st.columns([1, 1.25], gap="medium")
    with c1:
        with card("ml_cm"):
            show_fig(predictor.plot_confusion_matrix(chosen))
            cm = predictor.get_confusion_matrix(chosen)
            st.caption(
                f"💬 Phát hiện đúng **{cm[1, 1]}/{cm[1].sum()}** SV học lại thực tế (Recall {mrow['Recall (Học lại)']:.0%}); "
                f"trong các cảnh báo, {mrow['Precision (Học lại)']:.0%} là chính xác (Precision). "
                f"Có {cm[0, 1]} SV 'Đạt' bị cảnh báo nhầm — chấp nhận được với vai trò sàng lọc sớm."
            )
    with c2:
        with card("ml_fi"):
            show_fig(predictor.plot_feature_importance(chosen))
            top = predictor.get_feature_importance(chosen, 3)["Đặc trưng"].tolist()
            st.caption(f"💬 3 yếu tố ảnh hưởng mạnh nhất theo {chosen}: **{', '.join(top)}**.")

    # ---------------- Form dự đoán What-if ----------------
    with card("ml_whatif"):
        section("🧪 Mô phỏng What-if", "Điền sẵn từ một sinh viên có thật hoặc tự nhập thông số giả định rồi bấm Dự đoán.")
        prefill_id = st.selectbox(
            "Điền sẵn từ sinh viên có sẵn (tùy chọn)", df_db["student_id"].tolist(), index=None,
            placeholder="Để trống để dùng giá trị trung vị toàn trường", key="ml_prefill",
        )
        if prefill_id:
            base = df_db[df_db["student_id"] == prefill_id].iloc[0].to_dict()
        else:
            base = {c: df_db[c].median() for c in StudentPredictor.NUMERIC_FEATURES}
            base.update({c: df_db[c].mode().iloc[0] for c in StudentPredictor.CATEGORICAL_FEATURES})

        left, right = st.columns([1.5, 1], gap="large")
        with left:
            with st.form(f"form_predict_{prefill_id or 'new'}", border=False):
                st.markdown("**📚 Điểm quá trình**")
                a1, a2, a3 = st.columns(3)
                attendance = a1.slider("Chuyên cần (%)", 0.0, 100.0, clamp(base["attendance"], 0, 100), 0.5)
                midterm = a2.number_input("Điểm giữa kỳ", 0.0, 100.0, clamp(base["midterm_score"], 0, 100), 0.5)
                assignments = a3.number_input("Điểm bài tập", 0.0, 100.0, clamp(base["assignments_avg"], 0, 100), 0.5)
                a1, a2, a3 = st.columns(3)
                quizzes = a1.number_input("Điểm kiểm tra nhanh", 0.0, 100.0, clamp(base["quizzes_avg"], 0, 100), 0.5)
                projects = a2.number_input("Điểm dự án", 0.0, 100.0, clamp(base["projects_score"], 0, 100), 0.5)
                participation = a3.number_input(
                    f"Điểm tham gia (thang {participation_scale:g})", 0.0, float(participation_scale),
                    clamp(base["participation_score"], 0, participation_scale),
                    0.1 if participation_scale <= 10 else 0.5,
                )
                st.markdown("**🌙 Thông số phụ**")
                b1, b2, b3, b4 = st.columns(4)
                study = b1.number_input("Giờ tự học/tuần", 0.0, 168.0, clamp(base["study_hours"], 0, 168), 0.5)
                sleep = b2.number_input("Giờ ngủ/đêm", 2.0, 16.0, clamp(base["sleep_hours"], 2, 16), 0.1)
                stress = b3.slider("Stress (1–10)", 1, 10, int(clamp(base["stress_level"], 1, 10)))
                age = b4.number_input("Tuổi", 17, 60, int(clamp(base["age"], 17, 60)))
                b1, b2, b3 = st.columns(3)
                dep_opts = options_for(df_db, "department")
                department = b1.selectbox("Khoa", dep_opts, index=select_index(dep_opts, base["department"]))
                g_opts = options_for(df_db, "gender")
                gender = b2.selectbox("Giới tính", g_opts, index=select_index(g_opts, base["gender"]), format_func=vi_label)
                ex_opts = options_for(df_db, "extracurricular")
                extra = b3.selectbox("Ngoại khóa", ex_opts, index=select_index(ex_opts, base["extracurricular"]), format_func=vi_label)
                b1, b2, b3 = st.columns(3)
                net_opts = options_for(df_db, "internet_access")
                internet = b1.selectbox("Internet tại nhà", net_opts, index=select_index(net_opts, base["internet_access"]), format_func=vi_label)
                edu_opts = options_for(df_db, "parent_education")
                edu = b2.selectbox("Học vấn phụ huynh", edu_opts, index=select_index(edu_opts, base["parent_education"]), format_func=vi_label)
                inc_opts = options_for(df_db, "family_income")
                income = b3.selectbox("Thu nhập gia đình", inc_opts, index=select_index(inc_opts, base["family_income"]), format_func=vi_label)
                submitted = st.form_submit_button("🔮 Dự đoán", type="primary", width="stretch")

            if submitted:
                input_dict = {
                    "student_id": prefill_id, "attendance": attendance, "midterm_score": midterm,
                    "assignments_avg": assignments, "quizzes_avg": quizzes, "projects_score": projects,
                    "participation_score": participation, "study_hours": study, "sleep_hours": sleep,
                    "stress_level": stress, "age": age, "department": department, "gender": gender,
                    "extracurricular": extra, "internet_access": internet,
                    "parent_education": edu, "family_income": income,
                }
                result = predictor.predict_single(input_dict, chosen)
                st.session_state["last_prediction"] = result
                try:
                    db.save_prediction(
                        input_dict, result["model_used"], result["label"], result["fail_probability"], prefill_id
                    )
                except RuntimeError as e:
                    st.warning(f"Không lưu được lịch sử dự đoán: {e}")

        with right:
            st.markdown("**🎯 Kết quả**")
            result = st.session_state.get("last_prediction")
            if result:
                render_prediction(result)
                st.caption(
                    "Ngưỡng cảnh báo: < 30% An toàn · 30–60% Cần lưu ý · ≥ 60% Nguy cơ cao. "
                    "Kết quả mang tính tham khảo, hỗ trợ cố vấn học tập sàng lọc sớm."
                )
            else:
                st.info("Nhập thông số bên trái và bấm **🔮 Dự đoán** để xem kết quả.")

    # ---------------- Lịch sử dự đoán ----------------
    with card("ml_history"):
        h1, h2 = st.columns([4, 1])
        with h1:
            section("🕘 Lịch sử dự đoán", "50 lần dự đoán gần nhất, lưu trong bảng `prediction_history`.")
        with h2:
            if st.button("🧹 Xóa lịch sử", width="stretch"):
                try:
                    db.clear_prediction_history()
                    st.session_state["last_prediction"] = None
                    flash("success", "Đã xóa toàn bộ lịch sử dự đoán.")
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
        try:
            hist = db.get_prediction_history(limit=50)
        except Exception as e:  # noqa: BLE001
            hist = pd.DataFrame()
            st.error(f"Không tải được lịch sử: {e}")
        if hist.empty:
            st.caption("Chưa có lần dự đoán nào.")
        else:
            hist["student_id"] = hist["student_id"].fillna("— (giả định)")
            st.dataframe(
                vi_df(hist),
                hide_index=True,
                width="stretch",
                column_config={
                    COLUMN_LABELS_VI["fail_probability"]: st.column_config.ProgressColumn(
                        COLUMN_LABELS_VI["fail_probability"], min_value=0, max_value=100, format="%.2f%%"
                    ),
                    COLUMN_LABELS_VI["created_at"]: st.column_config.DatetimeColumn(
                        COLUMN_LABELS_VI["created_at"], format="DD/MM/YYYY HH:mm:ss"
                    ),
                },
            )


# =============================================================================
# ĐIỀU HƯỚNG TRANG
# =============================================================================
PAGE_RENDERERS = {
    PAGES[0]: page_overview,
    PAGES[1]: page_cleaning,
    PAGES[2]: page_crud,
    PAGES[3]: page_analysis,
    PAGES[4]: page_ml,
}
PAGE_RENDERERS[page]()
