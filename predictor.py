import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Optional, List

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from analyzer import PALETTE, new_figure, style_axes


class StudentPredictor:
    """
    Mô hình Machine Learning phân loại nhị phân dự đoán nguy cơ học lại:
        0 = "Đạt", 1 = "Học lại" (ứng với trang_thai == "Học lại").

    CHỐNG RÒ RỈ DỮ LIỆU (DATA LEAKAGE):
        - Chỉ dùng điểm quá trình + thông số hành vi/nhân khẩu học có sẵn TRƯỚC kỳ thi cuối.
        - Loại bỏ tuyệt đối điểm cuối kỳ, tổng điểm, xếp loại và các đặc trưng suy ra từ chúng.
        - Tiền xử lý (chuẩn hóa, mã hóa) nằm trong Pipeline nên chỉ học tham số trên tập train.
    """

    NUMERIC_FEATURES: List[str] = [
        "attendance", "midterm_score", "assignments_avg", "quizzes_avg", "projects_score",
        "participation_score", "study_hours", "sleep_hours", "stress_level", "age",
    ]
    CATEGORICAL_FEATURES: List[str] = [
        "department", "gender", "extracurricular", "internet_access",
        "parent_education", "family_income",
    ]
    # Các cột TUYỆT ĐỐI không được dùng làm đầu vào mô hình
    LEAKAGE_COLUMNS: List[str] = [
        "student_id", "first_name", "last_name", "email", "final_score", "total_score",
        "grade", "trang_thai", "diem_qua_trinh", "muc_chuyen_can", "hieu_suat_hoc_tap",
    ]
    LABELS = {0: "Đạt", 1: "Học lại"}

    # Tên hiển thị tiếng Việt cho biểu đồ tầm quan trọng đặc trưng
    FEATURE_LABELS_VI = {
        "attendance": "Chuyên cần (%)",
        "midterm_score": "Điểm giữa kỳ",
        "assignments_avg": "Điểm bài tập",
        "quizzes_avg": "Điểm kiểm tra nhanh",
        "projects_score": "Điểm dự án",
        "participation_score": "Điểm tham gia",
        "study_hours": "Giờ tự học/tuần",
        "sleep_hours": "Giờ ngủ/đêm",
        "stress_level": "Mức stress",
        "age": "Tuổi",
        "department": "Khoa",
        "gender": "Giới tính",
        "extracurricular": "Ngoại khóa",
        "internet_access": "Internet tại nhà",
        "parent_education": "Học vấn phụ huynh",
        "family_income": "Thu nhập gia đình",
    }

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.pipelines: Dict[str, Pipeline] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.confusion_matrices: Dict[str, np.ndarray] = {}
        self.comparison_df: pd.DataFrame = pd.DataFrame()
        self.best_model_name: Optional[str] = None
        self.n_train = 0
        self.n_test = 0
        self.class_distribution: Dict[str, int] = {}
        self.is_trained = False

    # =========================================================================
    # CHUẨN BỊ DỮ LIỆU
    # =========================================================================
    @property
    def feature_columns(self) -> List[str]:
        return self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES

    def _build_preprocessor(self) -> ColumnTransformer:
        """StandardScaler cho biến số + OneHotEncoder(handle_unknown='ignore') cho biến phân loại."""
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer([
            ("num", numeric_pipe, self.NUMERIC_FEATURES),
            ("cat", categorical_pipe, self.CATEGORICAL_FEATURES),
        ])

    def _build_models(self) -> Dict[str, Any]:
        """3 mô hình so sánh, đều đặt class_weight='balanced' để xử lý mất cân bằng lớp."""
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=self.random_state
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=6, class_weight="balanced", random_state=self.random_state
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=10, class_weight="balanced",
                random_state=self.random_state, n_jobs=-1
            ),
        }

    def prepare_data(self, df: pd.DataFrame):
        """Tách X (chỉ gồm đặc trưng hợp lệ) và y (1 = Học lại) từ DataFrame dữ liệu sạch."""
        required = self.feature_columns + ["trang_thai"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Dữ liệu thiếu các cột cần cho mô hình: {missing}")

        # Đảm bảo không cột rò rỉ nào lọt vào tập đặc trưng
        leaked = set(self.feature_columns) & set(self.LEAKAGE_COLUMNS)
        assert not leaked, f"Phát hiện cột rò rỉ dữ liệu trong tập đặc trưng: {leaked}"

        X = df[self.feature_columns].copy()
        for c in self.NUMERIC_FEATURES:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in self.CATEGORICAL_FEATURES:
            X[c] = X[c].astype(str).str.strip()
        y = (df["trang_thai"] == "Học lại").astype(int)
        return X, y

    # =========================================================================
    # HUẤN LUYỆN & ĐÁNH GIÁ
    # =========================================================================
    def train(self, df: pd.DataFrame) -> pd.DataFrame:
        """Chia 80/20 (stratify), huấn luyện 3 Pipeline và trả về bảng so sánh chỉ số trên tập test."""
        X, y = self.prepare_data(df)
        counts = y.value_counts()
        if len(counts) < 2 or counts.min() < 5:
            raise ValueError(
                "Dữ liệu chưa đủ để huấn luyện: cần cả 2 lớp 'Đạt' và 'Học lại', mỗi lớp tối thiểu 5 sinh viên."
            )
        self.class_distribution = {self.LABELS[k]: int(v) for k, v in counts.sort_index().items()}

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.random_state
        )
        self.n_train, self.n_test = len(X_train), len(X_test)

        rows = []
        for name, estimator in self._build_models().items():
            pipe = Pipeline([("preprocessor", self._build_preprocessor()), ("model", estimator)])
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1]

            m = {
                "Mô hình": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision (Học lại)": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
                "Recall (Học lại)": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
                "F1-Score (Học lại)": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_proba),
            }
            self.pipelines[name] = pipe
            self.metrics[name] = m
            self.confusion_matrices[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])
            rows.append(m)

        self.comparison_df = pd.DataFrame(rows).set_index("Mô hình").round(4)
        # Chọn mô hình tốt nhất theo F1-Score lớp "Học lại" (hòa thì ưu tiên ROC-AUC)
        self.best_model_name = (
            self.comparison_df.sort_values(["F1-Score (Học lại)", "ROC-AUC"], ascending=False).index[0]
        )
        self.is_trained = True
        return self.comparison_df

    def get_comparison_table(self) -> pd.DataFrame:
        """Bảng so sánh chỉ số đánh giá của 3 mô hình."""
        self._check_trained()
        return self.comparison_df.copy()

    def get_confusion_matrix(self, model_name: Optional[str] = None) -> np.ndarray:
        self._check_trained()
        return self.confusion_matrices[self._resolve(model_name)]

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi train(df) trước.")

    def _resolve(self, model_name: Optional[str]) -> str:
        name = model_name or self.best_model_name
        if name not in self.pipelines:
            raise ValueError(f"Không tồn tại mô hình '{name}'. Chọn một trong: {list(self.pipelines)}")
        return name

    # =========================================================================
    # DỰ ĐOÁN 1 SINH VIÊN (WHAT-IF)
    # =========================================================================
    @staticmethod
    def risk_level(fail_probability_pct: float) -> str:
        """Phân mức cảnh báo theo xác suất học lại (%)."""
        if fail_probability_pct < 30:
            return "An toàn"
        if fail_probability_pct < 60:
            return "Trung bình"
        return "Nguy cơ cao"

    def predict_single(self, input_dict: Dict[str, Any], model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Dự đoán cho 1 sinh viên (thật hoặc giả định).
        Trả về: nhãn ('Đạt' / 'Học lại'), xác suất học lại (%), mức cảnh báo và tên mô hình đã dùng.
        """
        self._check_trained()
        name = self._resolve(model_name)
        missing = [c for c in self.feature_columns if c not in input_dict]
        if missing:
            raise ValueError(f"Thiếu thông tin đầu vào: {missing}")

        row = pd.DataFrame([{c: input_dict[c] for c in self.feature_columns}])
        for c in self.NUMERIC_FEATURES:
            row[c] = pd.to_numeric(row[c], errors="coerce")
        for c in self.CATEGORICAL_FEATURES:
            row[c] = row[c].astype(str).str.strip()

        proba = float(self.pipelines[name].predict_proba(row)[0, 1])
        fail_pct = round(proba * 100.0, 2)
        return {
            "label": self.LABELS[int(proba >= 0.5)],
            "fail_probability": fail_pct,
            "risk_level": self.risk_level(fail_pct),
            "model_used": name,
        }

    # =========================================================================
    # TẦM QUAN TRỌNG ĐẶC TRƯNG & TRỰC QUAN HÓA
    # =========================================================================
    def _pretty_feature_name(self, raw: str) -> str:
        """Đổi tên đặc trưng sau ColumnTransformer (vd: 'cat__department_CS') sang tiếng Việt dễ đọc."""
        prefix, _, rest = raw.partition("__")
        if prefix == "num":
            return self.FEATURE_LABELS_VI.get(rest, rest)
        for col in sorted(self.CATEGORICAL_FEATURES, key=len, reverse=True):
            if rest.startswith(col + "_"):
                return f"{self.FEATURE_LABELS_VI.get(col, col)} = {rest[len(col) + 1:]}"
        return rest

    def get_feature_importance(self, model_name: Optional[str] = None, top_n: int = 10) -> pd.DataFrame:
        """
        Bảng Top N yếu tố ảnh hưởng mạnh nhất:
            - Cây quyết định / Rừng ngẫu nhiên: feature_importances_.
            - Hồi quy Logistic: |hệ số| (trên dữ liệu đã chuẩn hóa), kèm dấu chiều tác động.
        """
        self._check_trained()
        name = self._resolve(model_name)
        pipe = self.pipelines[name]
        names = pipe.named_steps["preprocessor"].get_feature_names_out()
        model = pipe.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
            direction = np.zeros_like(values)
        else:
            coef = model.coef_[0]
            values = np.abs(coef)
            direction = np.sign(coef)
        fi = pd.DataFrame({
            "Đặc trưng": [self._pretty_feature_name(n) for n in names],
            "Mức độ quan trọng": values,
            "Chiều tác động": direction,
        })
        return fi.sort_values("Mức độ quan trọng", ascending=False).head(top_n).reset_index(drop=True)

    def plot_feature_importance(self, model_name: Optional[str] = None, top_n: int = 10) -> plt.Figure:
        """Biểu đồ thanh ngang Top 10 yếu tố ảnh hưởng mạnh nhất tới nguy cơ học lại."""
        name = self._resolve(model_name)
        fi = self.get_feature_importance(name, top_n).iloc[::-1]

        fig, ax = new_figure(figsize=(7.5, 4.8))
        if (fi["Chiều tác động"] != 0).any():
            # Logistic: Coral = làm TĂNG nguy cơ học lại, Teal = làm GIẢM nguy cơ
            colors = [PALETTE["coral"] if d > 0 else PALETTE["teal"] for d in fi["Chiều tác động"]]
            xlabel = "|Hệ số hồi quy| (đỏ: tăng nguy cơ, xanh: giảm nguy cơ)"
        else:
            colors = [PALETTE["indigo"]] * len(fi)
            xlabel = "Mức độ quan trọng (feature importance)"
        bars = ax.barh(fi["Đặc trưng"], fi["Mức độ quan trọng"], color=colors, height=0.6, alpha=0.9)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8, color=PALETTE["slate"])
        ax.set_title(f"Top {len(fi)} yếu tố ảnh hưởng — {name}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
        ax.margins(x=0.15)
        style_axes(ax, "x")
        fig.tight_layout()
        return fig

    def plot_confusion_matrix(self, model_name: Optional[str] = None) -> plt.Figure:
        """Ma trận nhầm lẫn trên tập test (kèm số lượng và tỷ lệ % theo hàng thực tế)."""
        name = self._resolve(model_name)
        cm = self.confusion_matrices[name]
        row_sum = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0) * 100
        annot = np.array([[f"{cm[i, j]:,}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])

        cmap = sns.light_palette(PALETTE["indigo"], as_cmap=True)
        fig, ax = new_figure(figsize=(5.6, 4.6))
        sns.heatmap(
            cm, annot=annot, fmt="", cmap=cmap, cbar=False, linewidths=2, linecolor="white",
            xticklabels=["Đạt", "Học lại"], yticklabels=["Đạt", "Học lại"],
            annot_kws={"size": 11, "weight": "bold"}, ax=ax,
        )
        ax.set_title(f"Ma trận nhầm lẫn — {name}")
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        return fig


if __name__ == "__main__":
    # Kiểm thử nhanh mô hình trên file dữ liệu sạch (không cần MySQL)
    from cleaner import DataCleaner

    cleaner = DataCleaner()
    clean_df = cleaner.process("data/students_dirty.csv")
    df = pd.DataFrame([s.to_dict() for s in cleaner.to_student_objects(clean_df)])

    predictor = StudentPredictor()
    table = predictor.train(df)
    print("=== BẢNG SO SÁNH 3 MÔ HÌNH (TẬP TEST 20%) ===")
    print(table.to_string())
    print(f"\nPhân bố lớp: {predictor.class_distribution} | Train: {predictor.n_train} | Test: {predictor.n_test}")
    print(f"Mô hình tốt nhất theo F1 (Học lại): {predictor.best_model_name}")
    for name in predictor.pipelines:
        print(f"\nConfusion Matrix - {name}:\n{predictor.get_confusion_matrix(name)}")

    print("\nTop 10 yếu tố ảnh hưởng (mô hình tốt nhất):")
    print(predictor.get_feature_importance().to_string(index=False))

    sample = df.iloc[0].to_dict()
    print(f"\nDự đoán thử cho SV {sample['student_id']}: {predictor.predict_single(sample)}")
    predictor.plot_feature_importance().savefig("data/chart_5_feature_importance.png")
    predictor.plot_confusion_matrix().savefig("data/chart_6_confusion_matrix.png")
    plt.close("all")
    print("-> Đã lưu biểu đồ Feature Importance & Confusion Matrix vào thư mục data/")
