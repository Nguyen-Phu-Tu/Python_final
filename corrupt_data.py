import os
import pandas as pd
import numpy as np


class DataCorruptor:
    """
    Lớp giả lập dữ liệu thô (bẩn) có kiểm soát từ tập dữ liệu gốc trên Kaggle.
    Phục vụ kiểm thử quy trình 5 bước làm sạch dữ liệu và báo cáo giảng viên.
    """

    def __init__(self, input_path: str, output_path: str, log_path: str, seed: int = 42):
        self.input_path = input_path
        self.output_path = output_path
        self.log_path = log_path
        self.seed = seed
        self.audit_log = []
        np.random.seed(self.seed)

    def _write_log(self, message: str):
        """Ghi nhận nhật ký phá dữ liệu để in ra màn hình và lưu file báo cáo."""
        print(message)
        self.audit_log.append(message)

    def run(self):
        if not os.path.exists(self.input_path):
            raise FileNotFoundError(
                f"Không tìm thấy file gốc tại: {self.input_path}\n"
                f"Hãy chắc chắn bạn đã giải nén file CSV vào thư mục data/."
            )

        # 1. Đọc dữ liệu gốc
        df = pd.read_csv(self.input_path)
        n_rows_initial = len(df)
        self._write_log("=== BIÊN BẢN KIỂM TOÁN GIẢ LẬP DỮ LIỆU THÔ (DATA CORRUPTION LOG) ===")
        self._write_log(f"- File nguồn: {self.input_path}")
        self._write_log(f"- Số dòng ban đầu: {n_rows_initial} dòng | Số cột: {len(df.columns)} cột")
        self._write_log(f"- Random Seed cố định: {self.seed} (Đảm bảo tái lập 100% kết quả)\n")

        # -------------------------------------------------------------------------
        # KỊCH BẢN 1: Lỗi chuỗi, khoảng trắng thừa và viết hoa/thường lộn xộn (300 dòng)
        # -------------------------------------------------------------------------
        cat_cols = [c for c in ['Department', 'Gender', 'Grade', 'Internet_Access_at_Home'] if c in df.columns]
        idx_str = np.random.choice(df.index, size=300, replace=False)
        for col in cat_cols:
            df[col] = df[col].astype(object)
            sub_idx = np.random.choice(idx_str, size=120, replace=False)
            for i in sub_idx:
                val = str(df.loc[i, col])
                mode = np.random.choice(['upper', 'lower', 'spaces'])
                if mode == 'upper':
                    df.loc[i, col] = f"  {val.upper()} "
                elif mode == 'lower':
                    df.loc[i, col] = f" {val.lower()}  "
                else:
                    df.loc[i, col] = f"   {val}   "
        self._write_log(
            f"[1] Lỗi chuỗi & Khoảng trắng: Đã làm lệch định dạng chuỗi trên 300 dòng ở các cột {cat_cols}."
        )

        # -------------------------------------------------------------------------
        # KỊCH BẢN 2: Lỗi nhiễu số học & Giá trị ngoại lai - Outliers (150 dòng)
        # (Thực hiện trước khi chèn ký tự đơn vị để tránh xung đột kiểu dữ liệu)
        # -------------------------------------------------------------------------
        idx_outlier = np.random.choice(df.index, size=150, replace=False)
        idx_splits = np.array_split(idx_outlier, 5)

        if 'Midterm_Score' in df.columns:
            # Điểm số bị âm (lỗi nhập liệu)
            df.loc[idx_splits[0], 'Midterm_Score'] = np.random.uniform(-25.0, -5.0, size=len(idx_splits[0])).round(2)
        if 'Final_Score' in df.columns:
            # Điểm vượt quá thang 100
            df.loc[idx_splits[1], 'Final_Score'] = np.random.uniform(110.0, 250.0, size=len(idx_splits[1])).round(2)
        if 'Attendance (%)' in df.columns:
            # Chuyên cần âm hoặc > 100%
            df.loc[idx_splits[2], 'Attendance (%)'] = np.random.choice([-15.0, -5.5, 108.0, 125.0], size=len(idx_splits[2]))
        if 'Study_Hours_per_Week' in df.columns:
            # Một tuần chỉ có 168 giờ nhưng nhập giờ tự học > 170 giờ hoặc ngoại lai cao (65-80 giờ)
            df.loc[idx_splits[3], 'Study_Hours_per_Week'] = np.random.choice([68.0, 75.0, 175.0, 200.0, -10.0], size=len(idx_splits[3]))
        if 'Age' in df.columns:
            # Tuổi sinh viên đại học vô lý
            df.loc[idx_splits[4], 'Age'] = np.random.choice([5, 10, 95, 120, -20], size=len(idx_splits[4]))

        self._write_log(
            "[2] Lỗi nhiễu & Ngoại lai (Outliers): Đã chèn 150 dòng giá trị vô lý "
            "(điểm âm, điểm > 100, giờ học > 168h/tuần, tuổi âm hoặc > 90)."
        )

        # -------------------------------------------------------------------------
        # KỊCH BẢN 3: Lỗi dữ liệu khuyết (Missing Values - NaN) phân hóa theo ngữ cảnh (350 ô)
        # -------------------------------------------------------------------------
        # 3A. Nhóm điểm thành phần (150 ô) -> Khi làm sạch sẽ fill bằng 0 (quy ước không nộp bài)
        score_cols = [c for c in ['Assignments_Avg', 'Quizzes_Avg', 'Projects_Score'] if c in df.columns]
        count_3a = 0
        for col in score_cols:
            na_idx = np.random.choice(df.index, size=50, replace=False)
            df.loc[na_idx, col] = np.nan
            count_3a += len(na_idx)

        # 3B. Nhóm hành vi & chuyên cần (180 ô) -> Khi làm sạch PHẢI fill bằng Median (không được fill 0)
        behavior_cols = [c for c in ['Attendance (%)', 'Study_Hours_per_Week', 'Sleep_Hours_per_Night'] if c in df.columns]
        count_3b = 0
        for col in behavior_cols:
            na_idx = np.random.choice(df.index, size=60, replace=False)
            df.loc[na_idx, col] = np.nan
            count_3b += len(na_idx)

        # 3C. Nhóm định danh & nhãn kết quả (20 ô) -> Khi làm sạch bắt buộc phải xóa dòng (dropna)
        id_na_idx = np.random.choice(df.index, size=10, replace=False)
        grade_na_idx = np.random.choice(df.index.difference(id_na_idx), size=10, replace=False)
        if 'Student_ID' in df.columns:
            df.loc[id_na_idx, 'Student_ID'] = np.nan
        if 'Grade' in df.columns:
            df.loc[grade_na_idx, 'Grade'] = np.nan

        self._write_log(
            f"[3] Lỗi dữ liệu rỗng (NaN - Tổng 350 ô):\n"
            f"    + {count_3a} ô trống ở cột điểm thành phần {score_cols} (Sẽ điền bằng 0).\n"
            f"    + {count_3b} ô trống ở cột hành vi {behavior_cols} (Sẽ điền bằng Trung vị - Median).\n"
            f"    + 20 ô trống ở cột khóa chính Student_ID (10) và nhãn Grade (10) (Sẽ xóa bỏ dòng)."
        )

        # -------------------------------------------------------------------------
        # KỊCH BẢN 4: Lỗi kiểu dữ liệu & Gắn ký tự đơn vị đo vào ô số (250 dòng)
        # -------------------------------------------------------------------------
        valid_att_idx = df[df['Attendance (%)'].notna()].index
        idx_unit_att = np.random.choice(valid_att_idx, size=125, replace=False)
        df['Attendance (%)'] = df['Attendance (%)'].astype(object)
        for i in idx_unit_att:
            val = df.loc[i, 'Attendance (%)']
            if np.random.rand() > 0.5:
                df.loc[i, 'Attendance (%)'] = f"{val}%"
            else:
                df.loc[i, 'Attendance (%)'] = f"{str(val).replace('.', ',')} %"

        valid_study_idx = df[df['Study_Hours_per_Week'].notna()].index
        idx_unit_study = np.random.choice(valid_study_idx, size=125, replace=False)
        df['Study_Hours_per_Week'] = df['Study_Hours_per_Week'].astype(object)
        for i in idx_unit_study:
            val = df.loc[i, 'Study_Hours_per_Week']
            unit = np.random.choice(['h', ' giờ', ' hrs'])
            df.loc[i, 'Study_Hours_per_Week'] = f"{val}{unit}"

        self._write_log(
            "[4] Lỗi kiểu dữ liệu & Đơn vị đo: Đã gắn hậu tố ('%', 'h', 'giờ') và dấu phẩy thập phân "
            "vào 250 ô ở cột 'Attendance (%)' và 'Study_Hours_per_Week'."
        )

        # -------------------------------------------------------------------------
        # KỊCH BẢN 5: Lỗi trùng lặp bản ghi - Duplicates (100 dòng)
        # -------------------------------------------------------------------------
        clean_id_pool = df[df['Student_ID'].notna()].index
        # 80 dòng trùng lặp hoàn toàn 100% các cột
        dup_exact_idx = np.random.choice(clean_id_pool, size=80, replace=False)
        df_dup_exact = df.loc[dup_exact_idx].copy()

        # 20 dòng trùng khóa chính Student_ID nhưng lệch điểm số (lỗi nhập liệu 2 lần)
        remaining_pool = clean_id_pool.difference(dup_exact_idx)
        dup_id_idx = np.random.choice(remaining_pool, size=20, replace=False)
        df_dup_id = df.loc[dup_id_idx].copy()
        if 'Midterm_Score' in df_dup_id.columns:
            df_dup_id['Midterm_Score'] = 50.0

        # Gộp và xáo trộn thứ tự ngẫu nhiên toàn bảng
        df_corrupted = pd.concat([df, df_dup_exact, df_dup_id], ignore_index=True)
        df_corrupted = df_corrupted.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)

        self._write_log(
            "[5] Lỗi trùng lặp (Duplicates): Đã chèn thêm 100 dòng trùng "
            "(80 dòng trùng hoàn toàn + 20 dòng trùng mã Student_ID nhưng lệch điểm)."
        )

        # -------------------------------------------------------------------------
        # KỊCH BẢN 6: Xuất file CSV dùng dấu chấm phẩy (;) và lưu biên bản
        # -------------------------------------------------------------------------
        df_corrupted.to_csv(self.output_path, sep=';', index=False, encoding='utf-8')
        self._write_log(
            f"\n[6] Định dạng xuất file: Đã lưu thành công file '{self.output_path}' "
            f"với dấu phân cách ';' (Tổng số dòng sau khi phá: {len(df_corrupted)} dòng)."
        )

        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(self.audit_log))
        print(f"\n-> Đã lưu biên bản kiểm toán tại: {self.log_path}")


if __name__ == "__main__":
    # Tự động tìm file CSV gốc trong thư mục data/
    # Ưu tiên bộ dữ liệu "Biased" trước, chỉ dùng "Students Performance Dataset" khi không có file Biased
    possible_inputs = [
        "data/Students_Grading_Dataset_Biased.csv",
        "data/Students Performance Dataset.csv",
    ]
    selected_input = next((p for p in possible_inputs if os.path.exists(p)), possible_inputs[0])
    if selected_input != possible_inputs[0]:
        print(
            f"[CẢNH BÁO] Không tìm thấy '{possible_inputs[0]}'. "
            f"Chuyển sang dùng file dự phòng: '{selected_input}'.\n"
        )

    corruptor = DataCorruptor(
        input_path=selected_input,
        output_path="data/students_dirty.csv",
        log_path="data/audit_log_pha_data.txt",
        seed=42
    )
    corruptor.run()