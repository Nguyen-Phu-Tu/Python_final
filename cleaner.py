import re
import pandas as pd
import numpy as np
from typing import List, Union, IO, Dict, Any
from models import REQUIRED_INPUT_COLUMNS, Student


class DataCleaner:
    """
    Lớp thực hiện quy trình 5 bước làm sạch dữ liệu thô và tạo đặc trưng mới:
    Thu thập -> Kiểm tra -> Chuẩn hóa -> Xử lý nhiễu & ngoại lai -> Feature Engineering.
    """

    # Trọng số tính Điểm quá trình (tất cả thành phần đã quy về thang 100)
    DQT_WEIGHTS = {
        "midterm": 0.35,
        "assignments": 0.25,
        "quizzes": 0.15,
        "projects": 0.15,
        "participation": 0.10,
    }
    # Thứ tự 3 nhóm chuyên cần (dùng chung cho phân tích & biểu đồ)
    ATTENDANCE_LEVELS = ["Nguy hiểm (<70%)", "Trung bình (70-85%)", "Tốt (>85%)"]
    VALID_GRADES = ["A", "B", "C", "D", "F"]

    def __init__(self):
        self.report: Dict[str, Any] = {}
        # Thang đo của Participation_Score (10 hoặc 100) được phát hiện tự động từ dữ liệu
        self.participation_scale: float = 100.0

    # =========================================================================
    # CÁC HÀM TIỆN ÍCH TÁI SỬ DỤNG (dùng chung cho xử lý hàng loạt và CRUD từng sinh viên)
    # =========================================================================
    @staticmethod
    def _clean_numeric_unit(val) -> float:
        """Loại bỏ ký tự đơn vị ('%', 'h', 'giờ', 'hrs'), đổi dấu ',' thành '.' và ép kiểu float."""
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        # Thay dấu phẩy thập phân thành dấu chấm
        s = s.replace(",", ".")
        # Giữ lại chữ số, dấu chấm thập phân và dấu trừ
        s = re.sub(r"[^0-9.\-]", "", s)
        try:
            return float(s) if s != "" else np.nan
        except ValueError:
            return np.nan

    @staticmethod
    def detect_participation_scale(values) -> float:
        """
        Phát hiện thang đo thực tế của Participation_Score.
        Nếu 99% giá trị hợp lệ (không âm) đều <= 10 thì đây là thang [0, 10], ngược lại là thang [0, 100].
        Dùng phân vị 99% để không bị đánh lừa bởi một vài giá trị ngoại lai nhập sai.
        """
        s = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
        s = s[s >= 0]
        if s.empty:
            return 100.0
        return 10.0 if float(s.quantile(0.99)) <= 10.0 else 100.0

    @staticmethod
    def classify_attendance(att: float) -> str:
        """Phân nhóm mức độ chuyên cần theo 3 ngưỡng nghiệp vụ."""
        if att < 70.0:
            return "Nguy hiểm (<70%)"
        elif att <= 85.0:
            return "Trung bình (70-85%)"
        return "Tốt (>85%)"

    @staticmethod
    def compute_trang_thai(grade: str) -> str:
        """Trạng thái học phần: Grade F -> 'Học lại', các Grade còn lại -> 'Đạt'."""
        return "Học lại" if str(grade).strip().upper() == "F" else "Đạt"

    @classmethod
    def compute_diem_qua_trinh(
        cls,
        midterm: float,
        assignments: float,
        quizzes: float,
        projects: float,
        participation: float,
        participation_scale: float = 100.0,
    ) -> float:
        """
        Điểm quá trình (thang 100) = trung bình có trọng số các đầu điểm quá trình.
        Participation_Score được quy đổi về thang 100 trước khi nhân trọng số
        (ví dụ thang 10 thì nhân thêm 10).
        """
        w = cls.DQT_WEIGHTS
        participation_100 = participation * (100.0 / participation_scale)
        return round(
            w["midterm"] * midterm
            + w["assignments"] * assignments
            + w["quizzes"] * quizzes
            + w["projects"] * projects
            + w["participation"] * participation_100,
            2,
        )

    @staticmethod
    def compute_hieu_suat(diem_qua_trinh: float, study_hours: float) -> float:
        """Hiệu suất tự học = Điểm quá trình / Giờ tự học mỗi tuần (giờ học = 0 được thay bằng 1)."""
        hours = study_hours if study_hours and study_hours > 0 else 1.0
        return round(diem_qua_trinh / hours, 2)

    @classmethod
    def compute_derived_features(
        cls,
        midterm_score: float,
        assignments_avg: float,
        quizzes_avg: float,
        projects_score: float,
        participation_score: float,
        attendance: float,
        grade: str,
        study_hours: float,
        participation_scale: float = 100.0,
    ) -> Dict[str, Any]:
        """
        Tính lại 4 đặc trưng mới cho MỘT sinh viên đơn lẻ (dùng khi Thêm/Sửa sinh viên qua CRUD):
        diem_qua_trinh, trang_thai, muc_chuyen_can, hieu_suat_hoc_tap.
        """
        dqt = cls.compute_diem_qua_trinh(
            midterm_score, assignments_avg, quizzes_avg, projects_score,
            participation_score, participation_scale,
        )
        return {
            "diem_qua_trinh": dqt,
            "trang_thai": cls.compute_trang_thai(grade),
            "muc_chuyen_can": cls.classify_attendance(attendance),
            "hieu_suat_hoc_tap": cls.compute_hieu_suat(dqt, study_hours),
        }

    @classmethod
    def validate_student_input(cls, data: Dict[str, Any], participation_scale: float = 100.0) -> List[str]:
        """Kiểm tra miền giá trị hợp lệ của dữ liệu nhập tay; trả về danh sách thông báo lỗi (rỗng nếu hợp lệ)."""
        errors = []
        if not str(data.get("student_id", "")).strip():
            errors.append("Mã sinh viên không được để trống.")
        if str(data.get("grade", "")).strip().upper() not in cls.VALID_GRADES:
            errors.append("Xếp loại (Grade) phải thuộc A, B, C, D hoặc F.")
        ranges = {
            "age": (17, 60, "Tuổi"),
            "attendance": (0, 100, "Chuyên cần (%)"),
            "midterm_score": (0, 100, "Điểm giữa kỳ"),
            "final_score": (0, 100, "Điểm cuối kỳ"),
            "assignments_avg": (0, 100, "Điểm bài tập"),
            "quizzes_avg": (0, 100, "Điểm kiểm tra nhanh"),
            "participation_score": (0, participation_scale, "Điểm tham gia"),
            "projects_score": (0, 100, "Điểm dự án"),
            "total_score": (0, 100, "Tổng điểm"),
            "study_hours": (0, 168, "Giờ tự học/tuần"),
            "stress_level": (1, 10, "Mức độ căng thẳng"),
            "sleep_hours": (2, 16, "Giờ ngủ/đêm"),
        }
        for key, (lo, hi, label) in ranges.items():
            try:
                v = float(data.get(key))
            except (TypeError, ValueError):
                errors.append(f"{label} phải là số.")
                continue
            if not lo <= v <= hi:
                errors.append(f"{label} phải nằm trong khoảng [{lo:g}, {hi:g}] (hiện tại: {v:g}).")
        return errors

    @classmethod
    def build_student(cls, data: Dict[str, Any], participation_scale: float = 100.0) -> Student:
        """
        Tạo đối tượng Student hoàn chỉnh từ dữ liệu nhập tay (form CRUD):
        chuẩn hóa chuỗi, kiểm tra miền giá trị và tự động tính lại 4 đặc trưng mới.
        """
        errors = cls.validate_student_input(data, participation_scale)
        if errors:
            raise ValueError("Dữ liệu không hợp lệ:\n- " + "\n- ".join(errors))

        grade = str(data["grade"]).strip().upper()
        derived = cls.compute_derived_features(
            midterm_score=float(data["midterm_score"]),
            assignments_avg=float(data["assignments_avg"]),
            quizzes_avg=float(data["quizzes_avg"]),
            projects_score=float(data["projects_score"]),
            participation_score=float(data["participation_score"]),
            attendance=float(data["attendance"]),
            grade=grade,
            study_hours=float(data["study_hours"]),
            participation_scale=participation_scale,
        )
        return Student(
            student_id=str(data["student_id"]).strip(),
            first_name=str(data.get("first_name", "")).strip(),
            last_name=str(data.get("last_name", "")).strip(),
            email=str(data.get("email", "")).strip(),
            gender=str(data.get("gender", "")).strip().capitalize(),
            age=int(round(float(data["age"]))),
            department=str(data.get("department", "")).strip(),
            attendance=round(float(data["attendance"]), 2),
            midterm_score=round(float(data["midterm_score"]), 2),
            final_score=round(float(data["final_score"]), 2),
            assignments_avg=round(float(data["assignments_avg"]), 2),
            quizzes_avg=round(float(data["quizzes_avg"]), 2),
            participation_score=round(float(data["participation_score"]), 2),
            projects_score=round(float(data["projects_score"]), 2),
            total_score=round(float(data["total_score"]), 2),
            grade=grade,
            study_hours=round(float(data["study_hours"]), 2),
            extracurricular=str(data.get("extracurricular", "")).strip().capitalize(),
            internet_access=str(data.get("internet_access", "")).strip().capitalize(),
            parent_education=str(data.get("parent_education", "")).strip(),
            family_income=str(data.get("family_income", "")).strip(),
            stress_level=int(round(float(data["stress_level"]))),
            sleep_hours=round(float(data["sleep_hours"]), 2),
            **derived,
        )

    # =========================================================================
    # QUY TRÌNH LÀM SẠCH HÀNG LOẠT
    # =========================================================================
    def process(self, source: Union[str, IO]) -> pd.DataFrame:
        """Đọc nguồn dữ liệu CSV (tự động nhận diện dấu ';' hoặc ','), làm sạch và trả về DataFrame chuẩn."""
        # 1. THU THẬP & TỰ ĐỘNG NHẬN DIỆN DẤU PHÂN CÁCH (';' HOẶC ',')
        df = pd.read_csv(source, sep=None, engine="python", encoding="utf-8")
        df.columns = [c.strip() for c in df.columns]

        # Kiểm tra cấu trúc cột cố định (fix cứng)
        missing_cols = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"File CSV thiếu các cột bắt buộc sau: {missing_cols}")

        df = df[REQUIRED_INPUT_COLUMNS].copy()
        rows_initial = len(df)
        # Thống kê "TRƯỚC" khi làm sạch phục vụ biên bản đối chiếu Trước – Sau
        nan_before = int(df.isna().sum().sum())
        dup_rows_before = int(df.duplicated().sum())
        dup_id_before = int(df["Student_ID"].dropna().duplicated().sum())

        # 2. CHUẨN HÓA CHUỖI & KHOẢNG TRẮNG
        str_cols = [
            "Student_ID", "First_Name", "Last_Name", "Email", "Gender",
            "Department", "Grade", "Extracurricular_Activities",
            "Internet_Access_at_Home", "Parent_Education_Level", "Family_Income_Level"
        ]
        for col in str_cols:
            df[col] = df[col].apply(lambda x: str(x).strip() if pd.notna(x) else np.nan)

        # Chuẩn hóa viết hoa/thường cho các cột phân loại
        dept_map = {
            "cs": "CS",
            "engineering": "Engineering",
            "business": "Business",
            "mathematics": "Mathematics"
        }
        df["Department"] = df["Department"].apply(
            lambda x: dept_map.get(x.lower(), x.title()) if pd.notna(x) else np.nan
        )
        df["Gender"] = df["Gender"].apply(lambda x: x.capitalize() if pd.notna(x) else np.nan)
        df["Grade"] = df["Grade"].apply(
            lambda x: x.upper().replace("GRADE", "").strip() if pd.notna(x) else np.nan
        )
        for yn_col in ["Extracurricular_Activities", "Internet_Access_at_Home"]:
            df[yn_col] = df[yn_col].apply(lambda x: x.capitalize() if pd.notna(x) else np.nan)

        # 3. CHUẨN HÓA ĐƠN VỊ ĐO & ÉP KIỂU SỐ
        numeric_cols = [
            "Age", "Attendance (%)", "Midterm_Score", "Final_Score",
            "Assignments_Avg", "Quizzes_Avg", "Participation_Score",
            "Projects_Score", "Total_Score", "Study_Hours_per_Week",
            "Stress_Level (1-10)", "Sleep_Hours_per_Night"
        ]
        for col in numeric_cols:
            df[col] = df[col].apply(self._clean_numeric_unit)

        # Phát hiện thang đo thực tế của Participation_Score (thang 10 hoặc thang 100)
        self.participation_scale = self.detect_participation_scale(df["Participation_Score"])

        # 4. XÓA DÒNG LỖI KHÓA CHÍNH / NHÃN & LỌC TRÙNG LẶP
        before_na_drop = len(df)
        df = df.dropna(subset=["Student_ID", "Grade"])
        # Chỉ giữ lại các nhãn Grade hợp lệ
        df = df[df["Grade"].isin(self.VALID_GRADES)]
        rows_dropped_invalid_key = before_na_drop - len(df)

        before_dup = len(df)
        # Giữ bản ghi sau cùng nếu trùng Student_ID (cập nhật bản nhập mới nhất)
        df = df.drop_duplicates(subset=["Student_ID"], keep="last").reset_index(drop=True)
        rows_dropped_dup = before_dup - len(df)

        # 5. XỬ LÝ NHIỄU & NGOẠI LAI (OUTLIERS) TRƯỚC KHI ĐIỀN GIÁ TRỊ THIẾU
        outlier_count = 0

        # Miền hợp lệ các cột điểm thang 100: [0, 100]
        score_columns = [
            "Midterm_Score", "Final_Score", "Assignments_Avg",
            "Quizzes_Avg", "Projects_Score", "Total_Score"
        ]
        for col in score_columns:
            invalid_mask = (df[col] < 0) | (df[col] > 100)
            outlier_count += int(invalid_mask.sum())
            # Đưa giá trị âm về NaN để điền khuyết, giá trị > 100 cắt về trần 100
            df.loc[df[col] < 0, col] = np.nan
            df.loc[df[col] > 100, col] = 100.0

        # Participation_Score có ngưỡng riêng theo thang đo thực tế ([0, 10] hoặc [0, 100])
        p_max = self.participation_scale
        p_invalid = (df["Participation_Score"] < 0) | (df["Participation_Score"] > p_max)
        outlier_count += int(p_invalid.sum())
        df.loc[df["Participation_Score"] < 0, "Participation_Score"] = np.nan
        df.loc[df["Participation_Score"] > p_max, "Participation_Score"] = p_max

        # Chuyên cần [0, 100]
        att_invalid = (df["Attendance (%)"] < 0) | (df["Attendance (%)"] > 100)
        outlier_count += int(att_invalid.sum())
        df.loc[att_invalid, "Attendance (%)"] = np.nan

        # Tuổi sinh viên đại học hợp lệ [17, 60]
        age_invalid = (df["Age"] < 17) | (df["Age"] > 60)
        outlier_count += int(age_invalid.sum())
        df.loc[age_invalid, "Age"] = np.nan

        # Giờ tự học/tuần: loại bỏ số âm hoặc > 168h, sau đó xử lý ngoại lai bằng IQR
        study_invalid = (df["Study_Hours_per_Week"] < 0) | (df["Study_Hours_per_Week"] > 168)
        outlier_count += int(study_invalid.sum())
        df.loc[study_invalid, "Study_Hours_per_Week"] = np.nan

        q1 = df["Study_Hours_per_Week"].quantile(0.25)
        q3 = df["Study_Hours_per_Week"].quantile(0.75)
        upper_bound = q3 + 1.5 * (q3 - q1)
        iqr_outliers = df["Study_Hours_per_Week"] > upper_bound
        outlier_count += int(iqr_outliers.sum())
        df.loc[iqr_outliers, "Study_Hours_per_Week"] = round(upper_bound, 2)

        # Giờ ngủ/đêm hợp lệ [2, 16]
        sleep_invalid = (df["Sleep_Hours_per_Night"] < 2) | (df["Sleep_Hours_per_Night"] > 16)
        outlier_count += int(sleep_invalid.sum())
        df.loc[sleep_invalid, "Sleep_Hours_per_Night"] = np.nan

        # 6. ĐIỀN DỮ LIỆU KHUYẾT (MISSING VALUES) PHÂN HÓA THEO NGỮ CẢNH
        nan_filled_zero = 0
        nan_filled_median = 0
        nan_filled_mode = 0

        # Nhóm A: Điểm thành phần bị trống -> Điền 0 (quy ước không nộp bài)
        zero_fill_cols = ["Assignments_Avg", "Quizzes_Avg", "Projects_Score", "Participation_Score"]
        for col in zero_fill_cols:
            n_na = int(df[col].isna().sum())
            nan_filled_zero += n_na
            df[col] = df[col].fillna(0.0)

        # Nhóm B: Các cột còn lại bị trống -> Điền Trung vị (Median) theo từng Khoa (không được điền 0)
        median_fill_cols = [
            "Attendance (%)", "Study_Hours_per_Week", "Sleep_Hours_per_Night",
            "Midterm_Score", "Final_Score", "Total_Score", "Age", "Stress_Level (1-10)"
        ]
        for col in median_fill_cols:
            n_na = int(df[col].isna().sum())
            nan_filled_median += n_na
            df[col] = df.groupby("Department")[col].transform(lambda s: s.fillna(s.median()))
            # Phòng trường hợp cả khoa đều NaN thì lấy trung vị toàn trường
            df[col] = df[col].fillna(df[col].median())

        # Nhóm C: Điền Mode cho các cột phân loại phụ nếu còn thiếu
        mode_fill_cols = [
            "First_Name", "Last_Name", "Email", "Department", "Gender",
            "Extracurricular_Activities", "Internet_Access_at_Home",
            "Parent_Education_Level", "Family_Income_Level",
        ]
        for col in mode_fill_cols:
            n_na = int(df[col].isna().sum())
            if n_na:
                nan_filled_mode += n_na
                mode_vals = df[col].mode()
                df[col] = df[col].fillna(mode_vals.iloc[0] if not mode_vals.empty else "Không rõ")

        # Ép kiểu số nguyên cho Age và Stress_Level
        df["Age"] = df["Age"].round().astype(int)
        df["Stress_Level (1-10)"] = df["Stress_Level (1-10)"].round().astype(int)

        # 7. TẠO ĐẶC TRƯNG MỚI (FEATURE ENGINEERING) PHỤC VỤ PHÂN TÍCH
        # Đặc trưng 1: Điểm quá trình tích lũy (trung bình có trọng số các đầu điểm quá trình).
        # Participation_Score được quy đổi về thang 100 (nhân 10 nếu thang gốc là 10),
        # nhưng cột Participation_Score lưu trữ vẫn giữ nguyên giá trị gốc.
        w = self.DQT_WEIGHTS
        participation_100 = df["Participation_Score"] * (100.0 / self.participation_scale)
        df["Diem_Qua_Trinh"] = (
            w["midterm"] * df["Midterm_Score"]
            + w["assignments"] * df["Assignments_Avg"]
            + w["quizzes"] * df["Quizzes_Avg"]
            + w["projects"] * df["Projects_Score"]
            + w["participation"] * participation_100
        ).round(2)

        # Đặc trưng 2: Trạng thái học phần (Đạt / Học lại) theo yêu cầu đề bài
        df["Trang_Thai"] = df["Grade"].apply(self.compute_trang_thai)

        # Đặc trưng 3: Phân nhóm mức độ chuyên cần
        df["Muc_Chuyen_Can"] = df["Attendance (%)"].apply(self.classify_attendance)

        # Đặc trưng 4: Hiệu suất tự học (Điểm quá trình đạt được trên mỗi giờ tự học/tuần)
        df["Hieu_Suat_Hoc_Tap"] = (
            df["Diem_Qua_Trinh"] / df["Study_Hours_per_Week"].replace(0, 1.0)
        ).round(2)

        # Làm tròn toàn bộ các cột số thực về 2 chữ số thập phân
        float_cols = df.select_dtypes(include=["float64", "float32"]).columns
        df[float_cols] = df[float_cols].round(2)

        # Lưu báo cáo thống kê quá trình làm sạch
        self.report = {
            "rows_initial": rows_initial,
            "rows_final": len(df),
            "rows_dropped_invalid_key": rows_dropped_invalid_key,
            "rows_dropped_duplicate": rows_dropped_dup,
            "outliers_handled": outlier_count,
            "nan_filled_zero": nan_filled_zero,
            "nan_filled_median": nan_filled_median,
            "nan_filled_mode": nan_filled_mode,
            "nan_before": nan_before,
            "nan_after": int(df.isna().sum().sum()),
            "dup_rows_before": dup_rows_before,
            "dup_id_before": dup_id_before,
            "dup_id_after": int(df["Student_ID"].duplicated().sum()),
            "participation_scale": self.participation_scale,
        }
        return df

    @staticmethod
    def to_student_objects(df: pd.DataFrame) -> List[Student]:
        """Chuyển đổi DataFrame sạch thành danh sách các đối tượng Student (OOP)."""
        students = []
        for _, row in df.iterrows():
            students.append(
                Student(
                    student_id=str(row["Student_ID"]),
                    first_name=row["First_Name"],
                    last_name=row["Last_Name"],
                    email=row["Email"],
                    gender=row["Gender"],
                    age=int(row["Age"]),
                    department=row["Department"],
                    attendance=float(row["Attendance (%)"]),
                    midterm_score=float(row["Midterm_Score"]),
                    final_score=float(row["Final_Score"]),
                    assignments_avg=float(row["Assignments_Avg"]),
                    quizzes_avg=float(row["Quizzes_Avg"]),
                    participation_score=float(row["Participation_Score"]),
                    projects_score=float(row["Projects_Score"]),
                    total_score=float(row["Total_Score"]),
                    grade=row["Grade"],
                    study_hours=float(row["Study_Hours_per_Week"]),
                    extracurricular=row["Extracurricular_Activities"],
                    internet_access=row["Internet_Access_at_Home"],
                    parent_education=row["Parent_Education_Level"],
                    family_income=row["Family_Income_Level"],
                    stress_level=int(row["Stress_Level (1-10)"]),
                    sleep_hours=float(row["Sleep_Hours_per_Night"]),
                    diem_qua_trinh=float(row["Diem_Qua_Trinh"]),
                    trang_thai=row["Trang_Thai"],
                    muc_chuyen_can=row["Muc_Chuyen_Can"],
                    hieu_suat_hoc_tap=float(row["Hieu_Suat_Hoc_Tap"]),
                )
            )
        return students


if __name__ == "__main__":
    # Chạy kiểm thử pipeline làm sạch trên file vừa phá ở Bước 1 và xuất file CSV sạch
    cleaner = DataCleaner()
    clean_df = cleaner.process("data/students_dirty.csv")
    student_list = cleaner.to_student_objects(clean_df)

    print("=== KẾT QUẢ KIỂM THỬ LÀM SẠCH DỮ LIỆU (DATA CLEANING REPORT) ===")
    for k, v in cleaner.report.items():
        print(f"- {k}: {v}")
    print(f"- Thang đo Participation_Score phát hiện được: [0, {cleaner.participation_scale:g}]")
    print(f"- Số đối tượng Student (OOP) đã khởi tạo: {len(student_list)}")
    print("\n5 dòng dữ liệu sạch đầu tiên (kèm đặc trưng mới):")
    print(clean_df[[
        "Student_ID", "Department", "Attendance (%)", "Participation_Score",
        "Diem_Qua_Trinh", "Grade", "Trang_Thai", "Hieu_Suat_Hoc_Tap"
    ]].head())

    # Kiểm tra tính nhất quán: helper tính cho 1 sinh viên phải khớp kết quả xử lý hàng loạt
    s0 = student_list[0]
    derived = DataCleaner.compute_derived_features(
        s0.midterm_score, s0.assignments_avg, s0.quizzes_avg, s0.projects_score,
        s0.participation_score, s0.attendance, s0.grade, s0.study_hours,
        participation_scale=cleaner.participation_scale,
    )
    print(f"\nKiểm tra helper tính đặc trưng cho SV {s0.student_id}: {derived}")

    # Xuất file CSV sạch ra thư mục data/ để kiểm tra
    clean_df.to_csv("data/students_clean.csv", index=False, encoding="utf-8")
    print("\n-> Đã xuất dữ liệu sạch tại: data/students_clean.csv")
