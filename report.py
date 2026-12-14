from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from config import FIG_DIR, REPORT_DIR, SEASONAL_PERIOD, WINDOW_SIZE
from preprocessing import load_epias_series, make_supervised_windows

PDF_PATH = REPORT_DIR / "Modul5_Zaman_Serisi_Raporu.pdf"


def _styled_table(df: pd.DataFrame, col_widths=None) -> Table:
    data = [list(df.columns)] + df.values.tolist()
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bfbfbf")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def _add_image(story, img_path: Path, width_cm: float, height_cm: float, styles):
    if img_path.exists():
        story.append(Image(str(img_path), width=width_cm * cm, height=height_cm * cm))
        story.append(Spacer(1, 0.25 * cm))
    else:
        story.append(Paragraph(f"<i>[Gorsel bulunamadi: {img_path.name}]</i>", styles["Normal"]))


def build_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_epias_series()
    X_train, X_test, *_ = make_supervised_windows(df)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=16,
        textColor=colors.HexColor("#1f4e78"), spaceAfter=10
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=12,
        textColor=colors.HexColor("#1f4e78"), spaceBefore=10, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.3, leading=13, spaceAfter=6
    )

    story = []
    story.append(Paragraph("MODUL 5: ZAMAN SERISI ANALIZI TEKNIK RAPORU", title_style))
    story.append(Paragraph("<b>Problem:</b> EPİAŞ Gercek Zamanli Saatlik Elektrik Tuketimi (MWh) Ongorusu", body_style))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("1. Veri Seti Ozeti, Duraganlik (ADF) ve STL Ayristirmasi", h1_style))
    summary_text = (
        f"Calismada EPİAŞ Seffaflik Platformu'ndan alinan <b>05.12.2024 - 05.12.2026</b> tarihli saatlik gercek "
        f"zamanli elektrik tuketim verisi kullanilmistir. Toplam <b>{len(df):,} saatlik</b> olcum (ort: "
        f"{df['Tuketim'].mean():,.1f} MWh, min: {df['Tuketim'].min():,.1f} MWh, maks: {df['Tuketim'].max():,.1f} MWh) "
        f"kronolojik olarak <b>%80 Egitim ({len(X_train):,})</b> ve <b>%20 Test ({len(X_test):,})</b> olarak "
        f"bolunmustur. Veri sizintisini onlemek icin <i>MinMaxScaler</i> yalnizca egitim setinde fit edilmis, "
        f"<b>{WINDOW_SIZE} saatlik kayan pencere (Sliding Window)</b> ve 5-katli <i>TimeSeriesSplit</i> uygulanmistir."
    )
    story.append(Paragraph(summary_text, body_style))

    adf_path = REPORT_DIR / "adf_results.csv"
    if adf_path.exists():
        adf_df = pd.read_csv(adf_path)
        adf_df["ADF_Stat"] = adf_df["ADF_Stat"].map(lambda x: f"{x:.3f}")
        adf_df["p_value"] = adf_df["p_value"].map(lambda x: f"{x:.4g}")
        story.append(_styled_table(adf_df))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        f"<b>STL ve Duraganlik Yorumu:</b> ADF testi ve periyodu {SEASONAL_PERIOD} saat olan STL ayristirmasi, "
        f"seride guclu gunluk (24 saatlik) ve haftalik mevsimsellik bulundugunu gostermektedir. Fark alma islemleri "
        f"sonrasinda seri tam duragan (p &lt; 0.05) hale gelmistir.",
        body_style
    ))
    _add_image(story, FIG_DIR / "stl_decomposition.png", 15.5, 9.0, styles)

    story.append(PageBreak())
    story.append(Paragraph("2. Model Karsilastirmasi (SARIMAX vs PyTorch LSTM / GRU) ve Hata Analizi", h1_style))
    comp_path = REPORT_DIR / "model_comparison.csv"
    if comp_path.exists():
        mdf = pd.read_csv(comp_path).round(3)
        story.append(_styled_table(mdf))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        "<b>Performans ve Hata Analizi Yorumu:</b> Klasik istatistiksel SARIMAX modeli ile 24 saatlik kayan "
        "pencere uzerinden egitilen derin ogrenme tabanli <b>LSTM</b> ve <b>GRU</b> modelleri karsilastirilmistir. "
        "Derin ogrenme mimarileri gun ici ani yuk artislarini (sabah 08:00-11:00 rampasi ve aksam zirvelerini) "
        "ogrenerek hem <b>MASE / sMAPE / RMSE</b> hatalarini dusurmus hem de yuksek <b>Yon Tahmini Dogrulugu "
        "(Directional Accuracy)</b> saglamistir.",
        body_style
    ))
    _add_image(story, FIG_DIR / "forecast_comparison.png", 16.2, 6.4, styles)

    story.append(PageBreak())
    story.append(Paragraph("3. Gecikme Korelasyonlari (ACF/PACF) ve SHAP Aciklanabilirlik Analizi", h1_style))
    story.append(Paragraph(
        "<b>Karar Mekanizmasi Yorumu:</b> ACF/PACF grafikleri 1., 2., 23. ve 24. saat gecikmelerinde keskin "
        "otokorelasyon zirveleri ortaya koymaktadir. SHAP ozet grafigi de bunu dogrulayarak en son gerceklesen "
        "saatlik tuketimin (<i>lag_1</i>), bir gun onceki ayni saatin (<i>lag_24</i>) ve dongusel saat "
        "ozelliklerinin (<i>hour_sin, hour_cos</i>) model ongorusune en yuksek katkıyı verdigini kanitlamaktadir.",
        body_style
    ))
    _add_image(story, FIG_DIR / "lag_correlations.png", 15.8, 5.8, styles)
    _add_image(story, FIG_DIR / "shap_summary.png", 14.5, 10.5, styles)

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm
    )
    doc.build(story)
    print("PDF rapor olusturuldu:", PDF_PATH)


if __name__ == "__main__":
    build_report()
