import re
import mysql.connector
from mysql.connector import Error
import pandas as pd
from typing import List, Optional, Dict, Any
from models import Student, STUDENT_COLUMNS, ACADEMIC_COLUMNS, BEHAVIOR_COLUMNS


class DatabaseManager:
    """
    Lớp quản lý kết nối MySQL và thực thi các câu lệnh SQL thuần (không dùng ORM).
    Cơ sở dữ liệu gồm 4 bảng liên kết qua khóa `student_id`:
        - students           : thông tin định danh & nhân khẩu học (bảng cha)
        - academic_records   : điểm số & đặc trưng học tập (1-1 với students)
        - student_behaviors  : hành vi & hoàn cảnh gia đình (1-1 với students)
        - prediction_history : lịch sử dự đoán nguy cơ học lại (không ép khóa ngoại)
    """

    # Câu SELECT dùng chung: INNER JOIN 3 bảng để tái tạo đầy đủ hồ sơ sinh viên
    BASE_JOIN_SELECT = """
        SELECT
            s.student_id, s.first_name, s.last_name, s.email, s.gender, s.age, s.department,
            a.attendance, a.midterm_score, a.final_score, a.assignments_avg, a.quizzes_avg,
            a.participation_score, a.projects_score, a.total_score, a.grade,
            b.study_hours, b.extracurricular, b.internet_access, b.parent_education,
            b.family_income, b.stress_level, b.sleep_hours,
            a.diem_qua_trinh, a.trang_thai, a.muc_chuyen_can, a.hieu_suat_hoc_tap
        FROM students s
        INNER JOIN academic_records a ON a.student_id = s.student_id
        INNER JOIN student_behaviors b ON b.student_id = s.student_id
    """

    PREDICTION_INPUT_COLUMNS = [
        "student_id", "department", "attendance", "midterm_score", "assignments_avg",
        "quizzes_avg", "projects_score", "participation_score", "study_hours",
        "sleep_hours", "stress_level",
    ]

    def __init__(
        self,
        host: str = "localhost",
        user: str = "root",
        password: str = "123456",
        database: str = "quan_ly_sinh_vien",
        port: int = 3306
    ):
        # Tên database được ghép trực tiếp vào lệnh CREATE DATABASE (không tham số hóa được định danh),
        # nên bắt buộc kiểm tra chỉ gồm chữ, số và dấu gạch dưới để chống SQL Injection.
        if not re.fullmatch(r"[A-Za-z0-9_]+", database or ""):
            raise ValueError("Tên database chỉ được chứa chữ cái, chữ số và dấu gạch dưới (_).")
        self.config = {
            "host": host,
            "user": user,
            "password": password,
            "port": port,
            "connection_timeout": 5,
        }
        self.database = database

    # =========================================================================
    # TIỆN ÍCH KẾT NỐI & THỰC THI
    # =========================================================================
    def _get_connection(self, use_db: bool = True):
        """Tạo kết nối tới MySQL Server."""
        cfg = self.config.copy()
        if use_db:
            cfg["database"] = self.database
        return mysql.connector.connect(**cfg)

    def _query_df(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Thực thi câu SELECT (có tham số %s) và trả về DataFrame."""
        conn = None
        try:
            conn = self._get_connection(use_db=True)
            cursor = conn.cursor(dictionary=True)
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            cursor.close()
            return pd.DataFrame(rows)
        finally:
            if conn and conn.is_connected():
                conn.close()

    @staticmethod
    def _upsert_sql(table: str, columns: List[str]) -> str:
        """Sinh câu INSERT ... ON DUPLICATE KEY UPDATE cập nhật ĐẦY ĐỦ mọi cột (trừ khóa chính)."""
        col_list = ", ".join(columns)
        placeholders = ", ".join(["%s"] * len(columns))
        updates = ",\n            ".join(f"{c} = VALUES({c})" for c in columns if c != "student_id")
        return (
            f"INSERT INTO {table} ({col_list})\n"
            f"        VALUES ({placeholders})\n"
            f"        ON DUPLICATE KEY UPDATE\n            {updates};"
        )

    @staticmethod
    def _insert_sql(table: str, columns: List[str]) -> str:
        """Sinh câu INSERT thuần (dùng cho thêm mới từng sinh viên)."""
        return (
            f"INSERT INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join(['%s'] * len(columns))});"
        )

    @staticmethod
    def _update_sql(table: str, columns: List[str]) -> str:
        """Sinh câu UPDATE ... SET ... WHERE student_id = %s."""
        sets = ", ".join(f"{c} = %s" for c in columns if c != "student_id")
        return f"UPDATE {table} SET {sets} WHERE student_id = %s;"

    # =========================================================================
    # KHỞI TẠO / RESET CẤU TRÚC CSDL
    # =========================================================================
    def init_database(self):
        """
        Khởi tạo Database và 4 bảng bằng SQL thuần nếu chưa tồn tại.
        Tự động phát hiện cấu trúc 1 bảng cũ (students chứa cột midterm_score) để xóa và dựng lại.
        """
        conn = None
        try:
            # 1. Tạo Database nếu chưa có
            conn = self._get_connection(use_db=False)
            cursor = conn.cursor()
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS {self.database} "
                f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
            cursor.close()
            conn.close()

            conn = self._get_connection(use_db=True)
            cursor = conn.cursor()

            # 2. Kiểm tra tương thích schema cũ (1 bảng students chứa toàn bộ cột điểm)
            cursor.execute(
                """
                SELECT COUNT(*) FROM information_schema.COLUMNS
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = 'students' AND COLUMN_NAME = 'midterm_score';
                """,
                (self.database,),
            )
            is_legacy = cursor.fetchone()[0] > 0
            if is_legacy:
                # Xóa theo thứ tự an toàn: bảng con trước, bảng cha sau
                cursor.execute("SET FOREIGN_KEY_CHECKS = 0;")
                cursor.execute("DROP TABLE IF EXISTS academic_records;")
                cursor.execute("DROP TABLE IF EXISTS student_behaviors;")
                cursor.execute("DROP TABLE IF EXISTS students;")
                cursor.execute("SET FOREIGN_KEY_CHECKS = 1;")

            # 3. Tạo 4 bảng mới
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_id VARCHAR(20) PRIMARY KEY,
                first_name VARCHAR(50),
                last_name VARCHAR(50),
                email VARCHAR(100),
                gender VARCHAR(20),
                age INT,
                department VARCHAR(50),
                INDEX idx_students_department (department)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS academic_records (
                student_id VARCHAR(20) PRIMARY KEY,
                attendance FLOAT,
                midterm_score FLOAT,
                final_score FLOAT,
                assignments_avg FLOAT,
                quizzes_avg FLOAT,
                participation_score FLOAT,
                projects_score FLOAT,
                total_score FLOAT,
                grade VARCHAR(5),
                diem_qua_trinh FLOAT,
                trang_thai VARCHAR(20),
                muc_chuyen_can VARCHAR(30),
                hieu_suat_hoc_tap FLOAT,
                CONSTRAINT fk_academic_student FOREIGN KEY (student_id)
                    REFERENCES students(student_id)
                    ON DELETE CASCADE ON UPDATE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS student_behaviors (
                student_id VARCHAR(20) PRIMARY KEY,
                study_hours FLOAT,
                extracurricular VARCHAR(10),
                internet_access VARCHAR(10),
                parent_education VARCHAR(50),
                family_income VARCHAR(20),
                stress_level INT,
                sleep_hours FLOAT,
                CONSTRAINT fk_behavior_student FOREIGN KEY (student_id)
                    REFERENCES students(student_id)
                    ON DELETE CASCADE ON UPDATE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id VARCHAR(20) NULL,
                department VARCHAR(50),
                attendance FLOAT,
                midterm_score FLOAT,
                assignments_avg FLOAT,
                quizzes_avg FLOAT,
                projects_score FLOAT,
                participation_score FLOAT,
                study_hours FLOAT,
                sleep_hours FLOAT,
                stress_level INT,
                model_used VARCHAR(50),
                predicted_status VARCHAR(20),
                fail_probability FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)
            conn.commit()
            cursor.close()
        except Error as e:
            raise RuntimeError(f"Lỗi khởi tạo MySQL: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    def clear_all_data(self, include_history: bool = False):
        """
        Xóa sạch dữ liệu sinh viên (TRUNCATE) khi cần nạp lại bộ dữ liệu mới hoàn toàn.
        Tạm tắt kiểm tra khóa ngoại để TRUNCATE được bảng cha, sau đó bật lại.
        """
        tables = ["academic_records", "student_behaviors", "students"]
        if include_history:
            tables.append("prediction_history")
        conn = None
        try:
            conn = self._get_connection(use_db=True)
            cursor = conn.cursor()
            cursor.execute("SET FOREIGN_KEY_CHECKS = 0;")
            try:
                for t in tables:
                    cursor.execute(f"TRUNCATE TABLE {t};")
            finally:
                cursor.execute("SET FOREIGN_KEY_CHECKS = 1;")
            conn.commit()
            cursor.close()
        except Error as e:
            raise RuntimeError(f"Lỗi xóa dữ liệu MySQL: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    def reset_database(self):
        """Reset toàn bộ CSDL: đảm bảo đủ 4 bảng rồi xóa trắng cả dữ liệu sinh viên lẫn lịch sử dự đoán."""
        self.init_database()
        self.clear_all_data(include_history=True)

    # =========================================================================
    # LƯU HÀNG LOẠT
    # =========================================================================
    def save_students(self, students: List[Student], batch_size: int = 1000) -> int:
        """
        Lưu danh sách đối tượng Student (OOP) vào 3 bảng trong CÙNG MỘT transaction.
        Dùng ON DUPLICATE KEY UPDATE (cập nhật đầy đủ mọi cột) để upload lại file không bị lỗi trùng khóa.
        """
        if not students:
            return 0

        sql_students = self._upsert_sql("students", STUDENT_COLUMNS)
        sql_academic = self._upsert_sql("academic_records", ACADEMIC_COLUMNS)
        sql_behavior = self._upsert_sql("student_behaviors", BEHAVIOR_COLUMNS)

        conn = None
        try:
            conn = self._get_connection(use_db=True)
            conn.start_transaction()
            cursor = conn.cursor()
            # Bảng cha phải được ghi trước để thỏa ràng buộc khóa ngoại
            for i in range(0, len(students), batch_size):
                batch = students[i: i + batch_size]
                cursor.executemany(sql_students, [s.to_student_tuple() for s in batch])
                cursor.executemany(sql_academic, [s.to_academic_tuple() for s in batch])
                cursor.executemany(sql_behavior, [s.to_behavior_tuple() for s in batch])
            conn.commit()
            cursor.close()
            return len(students)
        except Error as e:
            if conn:
                conn.rollback()
            raise RuntimeError(f"Lỗi lưu dữ liệu vào MySQL: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    # =========================================================================
    # CRUD TỪNG SINH VIÊN
    # =========================================================================
    def get_student_by_id(self, student_id: str) -> Optional[Student]:
        """Lấy hồ sơ đầy đủ của 1 sinh viên (JOIN 3 bảng); trả về None nếu không tồn tại."""
        df = self._query_df(self.BASE_JOIN_SELECT + " WHERE s.student_id = %s;", (student_id.strip(),))
        if df.empty:
            return None
        return Student.from_dict(df.iloc[0].to_dict())

    def student_exists(self, student_id: str) -> bool:
        """Kiểm tra mã sinh viên đã tồn tại trong bảng students hay chưa."""
        df = self._query_df("SELECT 1 AS ok FROM students WHERE student_id = %s;", (student_id.strip(),))
        return not df.empty

    def add_student(self, student: Student) -> None:
        """Thêm mới 1 sinh viên vào 3 bảng trong cùng transaction; báo lỗi nếu trùng mã."""
        if self.student_exists(student.student_id):
            raise ValueError(f"Mã sinh viên '{student.student_id}' đã tồn tại.")
        conn = None
        try:
            conn = self._get_connection(use_db=True)
            conn.start_transaction()
            cursor = conn.cursor()
            cursor.execute(self._insert_sql("students", STUDENT_COLUMNS), student.to_student_tuple())
            cursor.execute(self._insert_sql("academic_records", ACADEMIC_COLUMNS), student.to_academic_tuple())
            cursor.execute(self._insert_sql("student_behaviors", BEHAVIOR_COLUMNS), student.to_behavior_tuple())
            conn.commit()
            cursor.close()
        except Error as e:
            if conn:
                conn.rollback()
            raise RuntimeError(f"Lỗi thêm sinh viên: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    def update_student(self, student: Student) -> None:
        """Cập nhật toàn bộ thông tin của 1 sinh viên trên cả 3 bảng trong cùng transaction."""
        if not self.student_exists(student.student_id):
            raise ValueError(f"Không tìm thấy sinh viên có mã '{student.student_id}'.")

        def params(values: tuple) -> tuple:
            # values[0] là student_id -> chuyển xuống cuối cho mệnh đề WHERE
            return tuple(values[1:]) + (values[0],)

        conn = None
        try:
            conn = self._get_connection(use_db=True)
            conn.start_transaction()
            cursor = conn.cursor()
            cursor.execute(self._update_sql("students", STUDENT_COLUMNS), params(student.to_student_tuple()))
            cursor.execute(self._update_sql("academic_records", ACADEMIC_COLUMNS), params(student.to_academic_tuple()))
            cursor.execute(self._update_sql("student_behaviors", BEHAVIOR_COLUMNS), params(student.to_behavior_tuple()))
            conn.commit()
            cursor.close()
        except Error as e:
            if conn:
                conn.rollback()
            raise RuntimeError(f"Lỗi cập nhật sinh viên: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    def delete_student(self, student_id: str) -> bool:
        """Xóa 1 sinh viên khỏi bảng cha; 2 bảng con tự xóa theo nhờ ON DELETE CASCADE."""
        conn = None
        try:
            conn = self._get_connection(use_db=True)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM students WHERE student_id = %s;", (student_id.strip(),))
            deleted = cursor.rowcount > 0
            conn.commit()
            cursor.close()
            return deleted
        except Error as e:
            if conn:
                conn.rollback()
            raise RuntimeError(f"Lỗi xóa sinh viên: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    # =========================================================================
    # TRUY VẤN & THỐNG KÊ (INNER JOIN 3 BẢNG)
    # =========================================================================
    def count_students(self) -> int:
        """Đếm số sinh viên hiện có (đủ hồ sơ trên cả 3 bảng)."""
        df = self._query_df(
            """
            SELECT COUNT(*) AS n FROM students s
            INNER JOIN academic_records a ON a.student_id = s.student_id
            INNER JOIN student_behaviors b ON b.student_id = s.student_id;
            """
        )
        return int(df.iloc[0]["n"]) if not df.empty else 0

    def fetch_all_dataframe(self) -> pd.DataFrame:
        """Lấy toàn bộ dữ liệu sạch (JOIN 3 bảng) trả về DataFrame bằng SQL thuần."""
        return self._query_df(self.BASE_JOIN_SELECT + " ORDER BY s.student_id;")

    def search_students(
        self,
        keyword: str = "",
        department: str = "Tất cả",
        trang_thai: str = "Tất cả",
        limit: int = 200
    ) -> pd.DataFrame:
        """Truy vấn lọc và tìm kiếm sinh viên trực tiếp bằng câu lệnh SQL thuần (JOIN + WHERE + LIKE)."""
        query = self.BASE_JOIN_SELECT + " WHERE 1=1"
        params: List[Any] = []

        if keyword.strip():
            query += (
                " AND (s.student_id LIKE %s OR s.first_name LIKE %s OR s.last_name LIKE %s"
                " OR CONCAT(s.first_name, ' ', s.last_name) LIKE %s)"
            )
            kw = f"%{keyword.strip()}%"
            params.extend([kw, kw, kw, kw])

        if department != "Tất cả":
            query += " AND s.department = %s"
            params.append(department)

        if trang_thai != "Tất cả":
            query += " AND a.trang_thai = %s"
            params.append(trang_thai)

        query += " ORDER BY a.diem_qua_trinh DESC LIMIT %s;"
        params.append(int(limit))
        return self._query_df(query, tuple(params))

    def get_department_summary_sql(self) -> pd.DataFrame:
        """
        Dùng SQL thuần (JOIN, GROUP BY, AVG, STDDEV_SAMP, CASE WHEN) để thống kê
        chỉ số học tập và tỷ lệ qua môn theo từng Khoa.
        """
        sql = """
        SELECT
            s.department AS Khoa,
            COUNT(*) AS Tong_SV,
            ROUND(AVG(a.diem_qua_trinh), 2) AS Diem_TB,
            ROUND(STDDEV_SAMP(a.diem_qua_trinh), 2) AS Do_Lech_Chuan,
            ROUND(AVG(a.attendance), 2) AS Chuyen_Can_TB,
            ROUND(AVG(b.study_hours), 2) AS Gio_Tu_Hoc_TB,
            ROUND(100.0 * SUM(CASE WHEN a.trang_thai = 'Đạt' THEN 1 ELSE 0 END) / COUNT(*), 2) AS Ty_Le_Qua_Mon_Pct
        FROM students s
        INNER JOIN academic_records a ON a.student_id = s.student_id
        INNER JOIN student_behaviors b ON b.student_id = s.student_id
        GROUP BY s.department
        ORDER BY Ty_Le_Qua_Mon_Pct DESC;
        """
        return self._query_df(sql)

    def get_at_risk_students_sql(
        self,
        att_threshold: float = 70.0,
        midterm_threshold: float = 55.0
    ) -> pd.DataFrame:
        """
        Chuyên đề 1 (Cảnh báo sớm): Dùng SQL thuần lọc danh sách sinh viên
        thuộc vùng báo động đỏ (chuyên cần thấp và điểm giữa kỳ thấp).
        """
        sql = """
        SELECT
            s.student_id, s.first_name, s.last_name, s.department,
            a.attendance, a.midterm_score, b.study_hours, b.stress_level,
            a.diem_qua_trinh, a.grade, a.trang_thai
        FROM students s
        INNER JOIN academic_records a ON a.student_id = s.student_id
        INNER JOIN student_behaviors b ON b.student_id = s.student_id
        WHERE a.attendance < %s AND a.midterm_score < %s
        ORDER BY a.attendance ASC, a.midterm_score ASC;
        """
        return self._query_df(sql, (att_threshold, midterm_threshold))

    # =========================================================================
    # LỊCH SỬ DỰ ĐOÁN (prediction_history)
    # =========================================================================
    def save_prediction(
        self,
        input_data: Dict[str, Any],
        model_used: str,
        predicted_status: str,
        fail_probability: float,
        student_id: Optional[str] = None,
    ) -> int:
        """Lưu 1 lần dự đoán vào bảng prediction_history; trả về id bản ghi vừa tạo."""
        sid = (student_id or input_data.get("student_id") or "").strip() or None
        values = [sid] + [input_data.get(c) for c in self.PREDICTION_INPUT_COLUMNS[1:]]
        values += [model_used, predicted_status, float(fail_probability)]
        columns = self.PREDICTION_INPUT_COLUMNS + ["model_used", "predicted_status", "fail_probability"]
        sql = (
            f"INSERT INTO prediction_history ({', '.join(columns)}) "
            f"VALUES ({', '.join(['%s'] * len(columns))});"
        )
        conn = None
        try:
            conn = self._get_connection(use_db=True)
            cursor = conn.cursor()
            cursor.execute(sql, tuple(values))
            new_id = cursor.lastrowid
            conn.commit()
            cursor.close()
            return int(new_id)
        except Error as e:
            if conn:
                conn.rollback()
            raise RuntimeError(f"Lỗi lưu lịch sử dự đoán: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()

    def get_prediction_history(self, limit: int = 50) -> pd.DataFrame:
        """Lấy các lần dự đoán gần nhất (mới nhất lên đầu)."""
        return self._query_df(
            "SELECT * FROM prediction_history ORDER BY created_at DESC, id DESC LIMIT %s;",
            (int(limit),),
        )

    def clear_prediction_history(self) -> None:
        """Xóa toàn bộ lịch sử dự đoán."""
        conn = None
        try:
            conn = self._get_connection(use_db=True)
            cursor = conn.cursor()
            cursor.execute("TRUNCATE TABLE prediction_history;")
            conn.commit()
            cursor.close()
        except Error as e:
            raise RuntimeError(f"Lỗi xóa lịch sử dự đoán: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()


if __name__ == "__main__":
    # Kiểm thử toàn luồng: Làm sạch -> Đổ vào MySQL (4 bảng) -> Truy vấn SQL thuần
    from cleaner import DataCleaner

    # NHỚ ĐỔI MẬT KHẨU MYSQL CỦA BẠN TẠI ĐÂY
    MYSQL_PASSWORD = "123456"

    cleaner = DataCleaner()
    clean_df = cleaner.process("data/students_dirty.csv")
    student_objs = cleaner.to_student_objects(clean_df)

    db = DatabaseManager(host="localhost", user="root", password=MYSQL_PASSWORD)
    db.init_database()
    inserted = db.save_students(student_objs)

    print(f"=== ĐÃ LƯU THÀNH CÔNG {inserted} SINH VIÊN SẠCH VÀO MYSQL (3 BẢNG) ===\n")
    print("Bảng thống kê theo Khoa truy vấn trực tiếp bằng SQL thuần (JOIN 3 bảng):")
    print(db.get_department_summary_sql().to_string(index=False))

    at_risk_df = db.get_at_risk_students_sql()
    print(f"\nSố sinh viên thuộc diện Cảnh báo sớm (Attendance < 70% & Midterm < 55): {len(at_risk_df)} sinh viên")

    sample = db.get_student_by_id(student_objs[0].student_id)
    print(f"\nKiểm tra CRUD - get_student_by_id: {sample}")
