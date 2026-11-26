import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend không cần màn hình, an toàn khi chạy trong Streamlit / server
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple

# =============================================================================
# CẤU HÌNH STYLE BIỂU ĐỒ DÙNG CHUNG (analyzer.py & predictor.py)
# =============================================================================
PALETTE = {
    "indigo": "#4F46E5",
    "teal": "#0D9488",  
    "amber": "#F59E0B",
    "coral": "#EF4444",
    "slate": "#64748B",
    "green": "#10B981",
    "text": "#0F172A",
    "muted": "#94A3B8",
}
# Bảng màu chính theo thứ tự ưu tiên: Indigo / Teal / Amber / Coral / Slate
CHART_COLORS = [PALETTE["indigo"], PALETTE["teal"], PALETTE["amber"], PALETTE["coral"], PALETTE["slate"]]
# Màu cố định cho từng xếp loại (A tốt nhất -> F kém nhất)
GRADE_COLORS = {
    "A": PALETTE["teal"],
    "B": PALETTE["indigo"],
    "C": PALETTE["slate"],
    "D": PALETTE["amber"],
    "F": PALETTE["coral"],
}
ATTENDANCE_ORDER = ["Nguy hiểm (<70%)", "Trung bình (70-85%)", "Tốt (>85%)"]
ATTENDANCE_COLORS = [PALETTE["coral"], PALETTE["amber"], PALETTE["teal"]]


def apply_chart_style() -> None:
    """Áp dụng phong cách biểu đồ thống nhất: nền trắng sạch, lưới mảnh, font cân đối, dpi=120."""
    sns.set_theme(style="white", palette=CHART_COLORS)
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 120,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",  # Hỗ trợ đầy đủ dấu tiếng Việt
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.labelcolor": PALETTE["text"],
        "axes.edgecolor": "#CBD5E1",
        "text.color": PALETTE["text"],
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
    })


def style_axes(ax, grid_axis: str = "y") -> None:
    """Bỏ viền trên & phải, thêm lưới mảnh (alpha=0.3) theo trục chỉ định."""
    sns.despine(ax=ax)
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)


def new_figure(figsize: Tuple[float, float] = (8, 4.6)):
    """Tạo Figure + Axes đã áp dụng style chung."""
    apply_chart_style()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


class StudentAnalyzer:
    """
    Lớp phân tích dữ liệu học tập chuyên sâu, tính toán các chỉ số thống kê,
    trực quan hóa 4 biểu đồ trọng tâm (Matplotlib + Seaborn), sinh nhận xét động và xuất file CSV/JSON.
    """

    def __init__(self, df: pd.DataFrame):
        if df is None or df.empty:
            raise ValueError("DataFrame đầu vào đang rỗng, không thể phân tích.")
        self.df = df.copy()
        apply_chart_style()

    # =========================================================================
    # 1. THỐNG KÊ MÔ TẢ CỐT LÕI (Mean, Median, Std, % Qua môn)
    # =========================================================================
    def get_overall_metrics(self) -> Dict[str, Any]:
        """Tính 4 chỉ số thống kê bắt buộc trên toàn bộ tập dữ liệu sạch."""
        total = len(self.df)
        passed = int((self.df["trang_thai"] == "Đạt").sum())
        failed = total - passed

        return {
            "tong_sv": total,
            "diem_tb": round(float(self.df["diem_qua_trinh"].mean()), 2),
            "diem_trung_vi": round(float(self.df["diem_qua_trinh"].median()), 2),
            "do_lech_chuan": round(float(self.df["diem_qua_trinh"].std()), 2) if total > 1 else 0.0,
            "ty_le_qua_mon": round(100.0 * passed / total, 2) if total > 0 else 0.0,
            "so_sv_dat": passed,
            "so_sv_hoc_lai": failed,
            "chuyen_can_tb": round(float(self.df["attendance"].mean()), 2),
            "so_khoa": int(self.df["department"].nunique()),
        }

    # =========================================================================
    # 2. BỐN CHUYÊN ĐỀ PHÂN TÍCH GIẢI QUYẾT VẤN ĐỀ THỰC TẾ
    # =========================================================================
    def analyze_early_warning(self) -> pd.DataFrame:
        """
        Chuyên đề 1: Tìm 'điểm gãy' chuyên cần để cảnh báo sớm sinh viên rớt môn.
        Thống kê số lượng, điểm TB và tỷ lệ rơi vào Grade F theo 3 nhóm chuyên cần.
        """
        grouped = (
            self.df.groupby("muc_chuyen_can")
            .agg(
                So_SV=("student_id", "count"),
                Diem_QT_TB=("diem_qua_trinh", "mean"),
                Diem_Cuoi_Ky_TB=("final_score", "mean"),
                Ty_Le_Rot_Pct=("trang_thai", lambda s: 100.0 * (s == "Học lại").mean()),
            )
            .reindex(ATTENDANCE_ORDER)
            .dropna(how="all")
            .reset_index()
        )
        for col in ["Diem_QT_TB", "Diem_Cuoi_Ky_TB", "Ty_Le_Rot_Pct"]:
            grouped[col] = grouped[col].round(2)
        return grouped

    def analyze_effort_burnout_matrix(self) -> pd.DataFrame:
        """
        Chuyên đề 2: Ma trận 'Nỗ lực - Kiệt sức' (Giờ tự học Cao/Thấp x Điểm Cao/Thấp).
        Đối chiếu thêm Giờ ngủ, Mức độ Stress và Hiệu suất học tập để khoanh vùng nhóm học sai phương pháp.
        """
        med_study = self.df["study_hours"].median()
        med_score = self.df["diem_qua_trinh"].median()

        def classify_quadrant(row):
            high_study = row["study_hours"] >= med_study
            high_score = row["diem_qua_trinh"] >= med_score
            if high_study and high_score:
                return "1. Học nhiều - Điểm cao (Tối ưu)"
            elif high_study and not high_score:
                return "2. Học nhiều - Điểm thấp (Cần hỗ trợ phương pháp)"
            elif not high_study and high_score:
                return "3. Học ít - Điểm cao (Hiệu suất vượt trội)"
            else:
                return "4. Học ít - Điểm thấp (Thiếu nỗ lực)"

        temp = self.df.copy()
        temp["Nhom_No_Luc"] = temp.apply(classify_quadrant, axis=1)

        summary = (
            temp.groupby("Nhom_No_Luc")
            .agg(
                So_SV=("student_id", "count"),
                Gio_Hoc_TB=("study_hours", "mean"),
                Diem_QT_TB=("diem_qua_trinh", "mean"),
                Hieu_Suat_TB=("hieu_suat_hoc_tap", "mean"),
                Gio_Ngu_TB=("sleep_hours", "mean"),
                Stress_TB=("stress_level", "mean"),
                Ty_Le_Rot_Pct=("trang_thai", lambda s: 100.0 * (s == "Học lại").mean()),
            )
            .reset_index()
        )
        for col in ["Gio_Hoc_TB", "Diem_QT_TB", "Hieu_Suat_TB", "Gio_Ngu_TB", "Stress_TB", "Ty_Le_Rot_Pct"]:
            summary[col] = summary[col].round(2)
        return summary

    def analyze_department_fairness(self) -> pd.DataFrame:
        """
        Chuyên đề 3: Kiểm định sự công bằng & cấu trúc đánh giá giữa các Khoa.
        So sánh nỗ lực đầu vào (Chuyên cần, Giờ tự học) với kết quả đầu ra (Mean, Median, Std, % Grade A & F).
        """
        summary = (
            self.df.groupby("department")
            .agg(
                Tong_SV=("student_id", "count"),
                Chuyen_Can_TB=("attendance", "mean"),
                Gio_Hoc_TB=("study_hours", "mean"),
                Diem_TB=("diem_qua_trinh", "mean"),
                Diem_Trung_Vi=("diem_qua_trinh", "median"),
                Do_Lech_Chuan=("diem_qua_trinh", "std"),
                Ty_Le_Grade_A_Pct=("grade", lambda s: 100.0 * (s == "A").mean()),
                Ty_Le_Rot_F_Pct=("grade", lambda s: 100.0 * (s == "F").mean()),
            )
            .reset_index()
        )
        for col in summary.columns:
            if col not in ["department", "Tong_SV"]:
                summary[col] = summary[col].round(2)
        return summary

    def analyze_external_factors(self) -> pd.DataFrame:
        """
        Chuyên đề 4: Đánh giá tác động của điều kiện ngoại cảnh (Internet tại nhà & Thu nhập gia đình)
        lên điểm bài tập, dự án và tỷ lệ qua môn để phân bổ nguồn lực hỗ trợ đúng đối tượng.
        """
        summary = (
            self.df.groupby(["internet_access", "family_income"])
            .agg(
                So_SV=("student_id", "count"),
                Chuyen_Can_TB=("attendance", "mean"),
                Diem_Bai_Tap_TB=("assignments_avg", "mean"),
                Diem_Du_An_TB=("projects_score", "mean"),
                Diem_QT_TB=("diem_qua_trinh", "mean"),
                Ty_Le_Qua_Mon_Pct=("trang_thai", lambda s: 100.0 * (s == "Đạt").mean()),
            )
            .reset_index()
        )
        for col in ["Chuyen_Can_TB", "Diem_Bai_Tap_TB", "Diem_Du_An_TB", "Diem_QT_TB", "Ty_Le_Qua_Mon_Pct"]:
            summary[col] = summary[col].round(2)
        return summary

    # =========================================================================
    # 3. NHẬN XÉT ĐỘNG (tính trực tiếp từ DataFrame kết quả, không ghi cứng con số)
    # =========================================================================
    def insight_early_warning(self, ew: pd.DataFrame = None) -> str:
        """Nhận xét động Chuyên đề 1: chênh lệch tỷ lệ rớt giữa nhóm chuyên cần thấp nhất và cao nhất."""
        ew = self.analyze_early_warning() if ew is None else ew
        ew = ew.dropna(subset=["Ty_Le_Rot_Pct"])
        if len(ew) < 2:
            return "Chưa đủ nhóm chuyên cần để so sánh."
        worst = ew.loc[ew["Ty_Le_Rot_Pct"].idxmax()]
        best = ew.loc[ew["Ty_Le_Rot_Pct"].idxmin()]
        gap = worst["Ty_Le_Rot_Pct"] - best["Ty_Le_Rot_Pct"]
        if gap >= 3.0:
            conclusion = (
                "Chuyên cần là 'điểm gãy' rõ rệt — cố vấn học tập nên ưu tiên nhắc nhở các sinh viên "
                "thuộc nhóm có tỷ lệ học lại cao ngay từ giữa kỳ."
            )
        else:
            conclusion = (
                "Chênh lệch giữa các nhóm khá nhỏ, cho thấy riêng chuyên cần chưa phải tín hiệu cảnh báo mạnh; "
                "nên kết hợp thêm điểm giữa kỳ (bộ lọc bên dưới) để khoanh vùng chính xác hơn."
            )
        return (
            f"Nhóm **{worst['muc_chuyen_can']}** có tỷ lệ học lại cao nhất (**{worst['Ty_Le_Rot_Pct']:.2f}%**, "
            f"{int(worst['So_SV']):,} SV), trong khi nhóm **{best['muc_chuyen_can']}** thấp nhất "
            f"(**{best['Ty_Le_Rot_Pct']:.2f}%**) — chênh lệch **{gap:.2f} điểm %**. "
            f"Điểm quá trình TB tương ứng: {worst['Diem_QT_TB']:.2f} so với {best['Diem_QT_TB']:.2f}. "
            + conclusion
        )

    def insight_effort_burnout(self, summary: pd.DataFrame = None) -> str:
        """Nhận xét động Chuyên đề 2: khoanh vùng nhóm 'Học nhiều - Điểm thấp' và hiệu suất thấp nhất."""
        summary = self.analyze_effort_burnout_matrix() if summary is None else summary
        if summary.empty:
            return "Chưa có dữ liệu để phân tích."
        total = summary["So_SV"].sum()
        low_eff = summary.loc[summary["Hieu_Suat_TB"].idxmin()]
        target = summary[summary["Nhom_No_Luc"].str.startswith("2.")]
        optimal = summary[summary["Nhom_No_Luc"].str.startswith("1.")]
        parts = []
        if not target.empty:
            t = target.iloc[0]
            parts.append(
                f"Nhóm *'Học nhiều - Điểm thấp'* gồm **{int(t['So_SV']):,} SV** "
                f"({100.0 * t['So_SV'] / total:.1f}% tổng số), tự học trung bình **{t['Gio_Hoc_TB']:.1f} giờ/tuần** "
                f"nhưng điểm quá trình chỉ đạt **{t['Diem_QT_TB']:.2f}** (hiệu suất {t['Hieu_Suat_TB']:.2f} điểm/giờ, "
                f"ngủ {t['Gio_Ngu_TB']:.1f} giờ/đêm, stress {t['Stress_TB']:.1f}/10)."
            )
            if not optimal.empty:
                o = optimal.iloc[0]
                parts.append(
                    f"So với nhóm *'Học nhiều - Điểm cao'* (TB {o['Gio_Hoc_TB']:.1f} giờ/tuần, điểm {o['Diem_QT_TB']:.2f}), "
                    f"thời gian học gần tương đương nhưng điểm thấp hơn **{o['Diem_QT_TB'] - t['Diem_QT_TB']:.2f} điểm**."
                )
        parts.append(
            f"Nhóm có hiệu suất tự học thấp nhất là **{low_eff['Nhom_No_Luc']}** ({low_eff['Hieu_Suat_TB']:.2f} điểm/giờ)."
        )
        parts.append(
            "**Giải pháp:** Tổ chức các buổi hướng dẫn phương pháp ôn tập và quản lý thời gian tập trung đúng nhóm "
            "'Học nhiều - Điểm thấp' thay vì khuyên tăng thêm giờ học."
        )
        return " ".join(parts)

    def insight_department_fairness(self, summary: pd.DataFrame = None) -> str:
        """Nhận xét động Chuyên đề 3: so sánh nỗ lực đầu vào và tỷ lệ F giữa các Khoa."""
        summary = self.analyze_department_fairness() if summary is None else summary
        if len(summary) < 2:
            return "Cần tối thiểu 2 khoa để so sánh mức độ công bằng."
        att_min, att_max = summary["Chuyen_Can_TB"].min(), summary["Chuyen_Can_TB"].max()
        sh_min, sh_max = summary["Gio_Hoc_TB"].min(), summary["Gio_Hoc_TB"].max()
        f_mean = float((self.df["grade"] == "F").mean() * 100.0)
        worst = summary.loc[summary["Ty_Le_Rot_F_Pct"].idxmax()]
        best = summary.loc[summary["Ty_Le_Rot_F_Pct"].idxmin()]
        most_var = summary.loc[summary["Do_Lech_Chuan"].idxmax()]
        return (
            f"Nỗ lực đầu vào giữa các khoa dao động hẹp: chuyên cần TB **{att_min:.1f}% – {att_max:.1f}%**, "
            f"giờ tự học TB **{sh_min:.1f} – {sh_max:.1f} giờ/tuần**. "
            f"Tuy nhiên, khoa **{worst['department']}** có tỷ lệ điểm F cao nhất (**{worst['Ty_Le_Rot_F_Pct']:.2f}%**, "
            f"mặt bằng chung toàn trường {f_mean:.2f}%), còn khoa **{best['department']}** thấp nhất "
            f"(**{best['Ty_Le_Rot_F_Pct']:.2f}%**). Khoa **{most_var['department']}** có độ phân tán điểm lớn nhất "
            f"(Std = {most_var['Do_Lech_Chuan']:.2f}). "
            f"**Giải pháp:** Khoa {worst['department']} cần rà soát độ khó đề thi cuối kỳ và tỷ trọng điểm thành phần."
        )

    def insight_external_factors(self, summary: pd.DataFrame = None) -> str:
        """Nhận xét động Chuyên đề 4: tác động của Internet & thu nhập lên điểm và tỷ lệ qua môn."""
        summary = self.analyze_external_factors() if summary is None else summary
        if summary.empty:
            return "Chưa có dữ liệu để phân tích."
        worst = summary.loc[summary["Ty_Le_Qua_Mon_Pct"].idxmin()]
        best = summary.loc[summary["Ty_Le_Qua_Mon_Pct"].idxmax()]
        by_net = self.df.groupby("internet_access").agg(
            bt=("assignments_avg", "mean"),
            da=("projects_score", "mean"),
            qm=("trang_thai", lambda s: 100.0 * (s == "Đạt").mean()),
        )
        net_text = ""
        if {"Yes", "No"}.issubset(by_net.index):
            y, n = by_net.loc["Yes"], by_net.loc["No"]
            net_text = (
                f"Sinh viên có Internet tại nhà đạt điểm bài tập TB **{y['bt']:.2f}** (không có: {n['bt']:.2f}), "
                f"điểm dự án **{y['da']:.2f}** (không có: {n['da']:.2f}), tỷ lệ qua môn {y['qm']:.2f}% so với {n['qm']:.2f}%. "
            )
        return (
            net_text
            + f"Phân nhóm có tỷ lệ qua môn thấp nhất là **Internet = {worst['internet_access']}, "
            f"Thu nhập = {worst['family_income']}** ({worst['Ty_Le_Qua_Mon_Pct']:.2f}%, {int(worst['So_SV']):,} SV); "
            f"cao nhất là **Internet = {best['internet_access']}, Thu nhập = {best['family_income']}** "
            f"({best['Ty_Le_Qua_Mon_Pct']:.2f}%). "
            "**Giải pháp:** Ưu tiên học bổng / hỗ trợ thiết bị và kết nối cho phân nhóm có tỷ lệ qua môn thấp nhất "
            "thay vì phân bổ dàn trải."
        )

    def describe_chart_1(self) -> str:
        """Nhận xét động cho Biểu đồ 1."""
        f_rate = self.df.groupby("department")["grade"].apply(lambda s: 100.0 * (s == "F").mean())
        a_rate = self.df.groupby("department")["grade"].apply(lambda s: 100.0 * (s == "A").mean())
        return (
            f"Khoa **{f_rate.idxmax()}** có tỷ lệ điểm F cao nhất ({f_rate.max():.2f}%), "
            f"khoa **{a_rate.idxmax()}** có tỷ lệ điểm A cao nhất ({a_rate.max():.2f}%)."
        )

    def describe_chart_2(self) -> str:
        """Nhận xét động cho Biểu đồ 2 (độ lệch phân phối)."""
        s = self.df["diem_qua_trinh"]
        mean_v, med_v, skew = s.mean(), s.median(), s.skew()
        if abs(skew) < 0.25:
            shape = "khá đối xứng"
        elif skew > 0:
            shape = "lệch phải (đuôi kéo về phía điểm cao)"
        else:
            shape = "lệch trái (đuôi kéo về phía điểm thấp)"
        return (
            f"Mean = **{mean_v:.2f}**, Median = **{med_v:.2f}** (chênh {abs(mean_v - med_v):.2f}); "
            f"độ lệch (skewness) = {skew:.2f} → phổ điểm {shape}, tập trung quanh mức ~{med_v:.0f} điểm."
        )

    def describe_chart_3(self) -> str:
        """Nhận xét động cho Biểu đồ 3."""
        med = self.df.groupby("muc_chuyen_can")["diem_qua_trinh"].median().reindex(ATTENDANCE_ORDER).dropna()
        if med.empty:
            return ""
        txt = ", ".join(f"{k}: {v:.2f}" for k, v in med.items())
        return f"Trung vị điểm quá trình theo nhóm chuyên cần — {txt}."

    def describe_chart_4(self) -> str:
        """Nhận xét động cho Biểu đồ 4: yếu tố tương quan mạnh nhất với Điểm QT."""
        cols = ["attendance", "study_hours", "sleep_hours", "stress_level", "midterm_score",
                "assignments_avg", "projects_score", "final_score"]
        labels = {
            "attendance": "Chuyên cần", "study_hours": "Giờ tự học", "sleep_hours": "Giờ ngủ",
            "stress_level": "Stress", "midterm_score": "Giữa kỳ", "assignments_avg": "Bài tập",
            "projects_score": "Dự án", "final_score": "Cuối kỳ",
        }
        corr = self.df[cols + ["diem_qua_trinh"]].corr()["diem_qua_trinh"].drop("diem_qua_trinh")
        top = corr.abs().sort_values(ascending=False)
        k1, k2 = top.index[0], top.index[1]
        beh = corr[["attendance", "study_hours", "sleep_hours", "stress_level"]]
        kb = beh.abs().idxmax()
        return (
            f"Điểm QT tương quan mạnh nhất với **{labels[k1]}** (r = {corr[k1]:.2f}) và **{labels[k2]}** "
            f"(r = {corr[k2]:.2f}); trong nhóm hành vi, **{labels[kb]}** ảnh hưởng rõ nhất (r = {corr[kb]:.2f})."
        )

    # =========================================================================
    # 4. TRỰC QUAN HÓA 4 BIỂU ĐỒ TRỌNG TÂM (Matplotlib + Seaborn)
    # =========================================================================
    def plot_1_grade_by_department(self) -> plt.Figure:
        """Biểu đồ 1: Biểu đồ cột chồng thể hiện tỷ lệ phân bổ xếp loại Grade (A-F) theo từng Khoa."""
        grade_order = ["A", "B", "C", "D", "F"]
        ct = pd.crosstab(self.df["department"], self.df["grade"], normalize="index") * 100
        ct = ct.reindex(columns=grade_order, fill_value=0)

        fig, ax = new_figure()
        ct.plot(
            kind="bar", stacked=True, color=[GRADE_COLORS[g] for g in grade_order],
            ax=ax, edgecolor="white", linewidth=0.8, width=0.62,
        )
        ax.set_title("Tỷ lệ xếp loại Grade (A–F) theo từng Khoa")
        ax.set_xlabel("Khoa")
        ax.set_ylabel("Tỷ lệ (%)")
        ax.set_ylim(0, 100)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Xếp loại", bbox_to_anchor=(1.01, 1), loc="upper left")
        style_axes(ax, "y")

        # Ghi nhãn phần trăm lên các khối đủ lớn (>= 5%)
        for container in ax.containers:
            labels = [f"{v:.1f}%" if v >= 5 else "" for v in container.datavalues]
            ax.bar_label(container, labels=labels, label_type="center", fontsize=8, color="white", fontweight="bold")

        fig.tight_layout()
        return fig

    def plot_2_score_distribution(self) -> plt.Figure:
        """Biểu đồ 2: Histogram + đường KDE phân phối Điểm quá trình kèm đường Trung bình & Trung vị."""
        mean_val = self.df["diem_qua_trinh"].mean()
        median_val = self.df["diem_qua_trinh"].median()

        fig, ax = new_figure()
        sns.histplot(
            self.df["diem_qua_trinh"], bins=30, kde=True, color=PALETTE["indigo"],
            alpha=0.35, edgecolor="white", linewidth=0.6, ax=ax,
        )
        if ax.lines:
            ax.lines[0].set_color(PALETTE["indigo"])
            ax.lines[0].set_linewidth(2)

        ax.axvline(mean_val, color=PALETTE["coral"], linestyle="--", linewidth=1.8, label=f"Trung bình: {mean_val:.2f}")
        ax.axvline(median_val, color=PALETTE["teal"], linestyle="-", linewidth=1.8, label=f"Trung vị: {median_val:.2f}")

        ax.set_title("Phân phối Điểm quá trình (kèm Trung bình & Trung vị)")
        ax.set_xlabel("Điểm quá trình (thang 100)")
        ax.set_ylabel("Số lượng sinh viên")
        ax.legend(loc="upper left")
        style_axes(ax, "y")

        fig.tight_layout()
        return fig

    def plot_3_boxplot_attendance(self) -> plt.Figure:
        """Biểu đồ 3: Boxplot so sánh trung vị, độ phân tán và ngoại lai điểm số theo Mức chuyên cần."""
        order = [o for o in ATTENDANCE_ORDER if o in set(self.df["muc_chuyen_can"])]
        colors = [ATTENDANCE_COLORS[ATTENDANCE_ORDER.index(o)] for o in order]

        fig, ax = new_figure()
        sns.boxplot(
            data=self.df,
            x="muc_chuyen_can",
            y="diem_qua_trinh",
            order=order,
            hue="muc_chuyen_can",
            hue_order=order,
            palette=colors,
            legend=False,
            width=0.5,
            linewidth=1.1,
            flierprops={"marker": "o", "markersize": 3, "markerfacecolor": PALETTE["muted"], "markeredgecolor": "none"},
            boxprops={"alpha": 0.85},
            ax=ax,
        )

        ax.set_title("Điểm quá trình theo Nhóm chuyên cần")
        ax.set_xlabel("Mức độ chuyên cần")
        ax.set_ylabel("Điểm quá trình (thang 100)")
        style_axes(ax, "y")

        fig.tight_layout()
        return fig

    def plot_4_correlation_heatmap(self) -> plt.Figure:
        """Biểu đồ 4: Bản đồ nhiệt (Heatmap) thể hiện ma trận tương quan giữa các biến hành vi và điểm số."""
        corr_cols = [
            "attendance", "study_hours", "sleep_hours", "stress_level",
            "midterm_score", "assignments_avg", "projects_score",
            "final_score", "diem_qua_trinh"
        ]
        corr_matrix = self.df[corr_cols].corr()

        # Đổi nhãn trục sang tiếng Việt cho dễ đọc trên báo cáo
        label_map = {
            "attendance": "Chuyên cần",
            "study_hours": "Giờ tự học",
            "sleep_hours": "Giờ ngủ",
            "stress_level": "Stress",
            "midterm_score": "Giữa kỳ",
            "assignments_avg": "Bài tập",
            "projects_score": "Dự án",
            "final_score": "Cuối kỳ",
            "diem_qua_trinh": "Điểm QT",
        }
        corr_matrix = corr_matrix.rename(index=label_map, columns=label_map)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

        cmap = sns.diverging_palette(10, 250, s=75, l=50, as_cmap=True)  # Đỏ san hô <-> Indigo
        fig, ax = new_figure(figsize=(8, 5.6))
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=1.5,
            linecolor="white",
            annot_kws={"size": 8},
            cbar_kws={"shrink": 0.75},
            square=False,
            ax=ax
        )
        ax.set_title("Ma trận tương quan giữa hành vi học tập và điểm số")
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)

        fig.tight_layout()
        return fig

    # =========================================================================
    # 5. XUẤT DỮ LIỆU KẾT QUẢ RA CSV & JSON
    # =========================================================================
    def export_to_csv_bytes(self) -> bytes:
        """Xuất toàn bộ dữ liệu sạch kèm đặc trưng mới sang định dạng CSV (UTF-8 có BOM để mở đẹp trên Excel)."""
        return self.df.to_csv(index=False).encode("utf-8-sig")

    def export_to_json_bytes(self) -> bytes:
        """Xuất toàn bộ dữ liệu sạch sang định dạng JSON chuẩn UTF-8."""
        return self.df.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8")


if __name__ == "__main__":
    # Kiểm thử nhanh module phân tích từ dữ liệu sạch trong MySQL
    from database import DatabaseManager

    # Đổi mật khẩu khớp với máy của bạn
    db = DatabaseManager(host="localhost", user="root", password="123456")
    df_mysql = db.fetch_all_dataframe()

    analyzer = StudentAnalyzer(df_mysql)
    print("=== 1. CHỈ SỐ THỐNG KÊ TỔNG QUAN ===")
    for k, v in analyzer.get_overall_metrics().items():
        print(f"- {k}: {v}")

    print("\n=== 2. CHUYÊN ĐỀ 1: CẢNH BÁO SỚM THEO CHUYÊN CẦN ===")
    print(analyzer.analyze_early_warning().to_string(index=False))
    print(analyzer.insight_early_warning())

    print("\n=== 3. CHUYÊN ĐỀ 2: MA TRẬN NỖ LỰC - KIỆT SỨC ===")
    print(analyzer.analyze_effort_burnout_matrix().to_string(index=False))
    print(analyzer.insight_effort_burnout())

    print("\n=== 4. CHUYÊN ĐỀ 3: ĐÁNH GIÁ CÔNG BẰNG GIỮA CÁC KHOA ===")
    print(analyzer.analyze_department_fairness().to_string(index=False))
    print(analyzer.insight_department_fairness())

    print("\n=== 5. CHUYÊN ĐỀ 4: TÁC ĐỘNG NGOẠI CẢNH (INTERNET & THU NHẬP) ===")
    print(analyzer.analyze_external_factors().to_string(index=False))
    print(analyzer.insight_external_factors())

    # Kiểm thử xuất 4 biểu đồ ra file ảnh trong thư mục data/ để xem trước
    analyzer.plot_1_grade_by_department().savefig("data/chart_1_grade_dept.png")
    analyzer.plot_2_score_distribution().savefig("data/chart_2_distribution.png")
    analyzer.plot_3_boxplot_attendance().savefig("data/chart_3_boxplot.png")
    analyzer.plot_4_correlation_heatmap().savefig("data/chart_4_heatmap.png")
    plt.close("all")
    print("\n-> Đã xuất kiểm thử thành công 4 biểu đồ PNG vào thư mục data/!")
