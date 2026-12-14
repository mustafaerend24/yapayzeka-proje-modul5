from pathlib import Path

RANDOM_STATE = 42
TEST_FRACTION = 0.20
WINDOW_SIZE = 24       # 24 saatlik kayan pencere (sliding window)
SEASONAL_PERIOD = 24   # gunluk mevsimsellik

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"
