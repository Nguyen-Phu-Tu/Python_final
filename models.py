from dataclasses import dataclass, asdict, fields
from typing import Tuple, Dict, Any

# Cố định (fix cứng) danh sách các cột bắt buộc phải có từ file CSV đầu vào
REQUIRED_INPUT_COLUMNS = [
    "Student_ID", "First_Name", "Last_Name", "Email", "Gender", "Age",
    "Department", "Attendance (%)", "Midterm_Score", "Final_Score",
    "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score",
    "Total_Score", "Grade", "Study_Hours_per_Week", "Extracurricular_Activities",
    "Internet_Access_at_Home", "Parent_Education_Level", "Family_Income_Level",
    "Stress_Level (1-10)", "Sleep_Hours_per_Night"
]

# Thứ tự cột của từng bảng MySQL (dùng chung cho câu lệnh INSERT / UPDATE trong database.py)
STUDENT_COLUMNS = [
    "student_id", "first_name", "last_name", "email", "gender", "age", "department",
]
ACADEMIC_COLUMNS = [
    "student_id", "attendance", "midterm_score", "final_score", "assignments_avg",
    "quizzes_avg", "participation_score", "projects_score", "total_score", "grade",
    "diem_qua_trinh", "trang_thai", "muc_chuyen_can", "hieu_suat_hoc_tap",
]
BEHAVIOR_COLUMNS = [
    "student_id", "study_hours", "extracurricular", "internet_access",
    "parent_education", "family_income", "stress_level", "sleep_hours",
]


@dataclass
class Student:
    """
    Lớp đối tượng Sinh viên (OOP) đại diện cho một bản ghi dữ liệu sạch
    kèm theo các đặc trưng mới (Feature Engineering) phục vụ lưu trữ MySQL và xuất JSON.
    """
    student_id: str
    first_name: str
    last_name: str
    email: str
    gender: str
    age: int
    department: str
    attendance: float
    midterm_score: float
    final_score: float
    assignments_avg: float
    quizzes_avg: float
    participation_score: float
    projects_score: float
    total_score: float
    grade: str
    study_hours: float
    extracurricular: str
    internet_access: str
    parent_education: str
    family_income: str
    stress_level: int
    sleep_hours: float
    # Các đặc trưng mới được tạo ra từ quy trình xử lý dữ liệu
    diem_qua_trinh: float
    trang_thai: str
    muc_chuyen_can: str
    hieu_suat_hoc_tap: float

    def _values(self, columns) -> Tuple[Any, ...]:
        """Lấy giá trị các thuộc tính theo đúng thứ tự danh sách cột truyền vào."""
        return tuple(getattr(self, c) for c in columns)

    def to_student_tuple(self) -> Tuple[Any, ...]:
        """Tuple dữ liệu cho bảng `students` (thông tin định danh & nhân khẩu học)."""
        return self._values(STUDENT_COLUMNS)

    def to_academic_tuple(self) -> Tuple[Any, ...]:
        """Tuple dữ liệu cho bảng `academic_records` (điểm số & đặc trưng mới)."""
        return self._values(ACADEMIC_COLUMNS)

    def to_behavior_tuple(self) -> Tuple[Any, ...]:
        """Tuple dữ liệu cho bảng `student_behaviors` (hành vi & hoàn cảnh gia đình)."""
        return self._values(BEHAVIOR_COLUMNS)

    def to_sql_tuple(self) -> Tuple[Any, ...]:
        """Chuyển toàn bộ thuộc tính thành tuple theo thứ tự khai báo (giữ tương thích phiên bản cũ)."""
        return tuple(getattr(self, f.name) for f in fields(self))

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi đối tượng thành dictionary phục vụ xuất định dạng JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Student":
        """Khởi tạo đối tượng Student từ dictionary (ví dụ: một dòng kết quả truy vấn MySQL)."""
        names = [f.name for f in fields(cls)]
        missing = [n for n in names if n not in data]
        if missing:
            raise ValueError(f"Thiếu thông tin để tạo đối tượng Student: {missing}")
        # Ép các kiểu số NumPy (np.int64, np.float64...) về kiểu Python thuần để MySQL Connector xử lý được
        return cls(**{n: (data[n].item() if hasattr(data[n], "item") else data[n]) for n in names})
