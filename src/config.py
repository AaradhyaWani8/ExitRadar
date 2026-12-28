from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
WEB_DATA_DIR = PROJECT_ROOT / "web" / "data"

RAW_DATA_FILENAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
RAW_DATA_PATH = RAW_DATA_DIR / RAW_DATA_FILENAME

RANDOM_STATE = 42
TARGET_COL = "Attrition"

KNOWN_DROP_COLS = [
    "EmployeeCount",
    "StandardHours",
    "Over18",
    "EmployeeNumber",
]