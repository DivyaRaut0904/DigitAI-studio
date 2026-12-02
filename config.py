from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "digit_cnn.keras"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
ASSET_DIR = PROJECT_ROOT / "assets"
MODEL_HISTORY_PATH = OUTPUT_DIR / "training_history.json"
TEST_METRICS_PATH = OUTPUT_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"
TRAINING_PLOT_PATH = OUTPUT_DIR / "training_history.png"
SAMPLE_PREDICTIONS_PATH = OUTPUT_DIR / "sample_predictions.png"

IMAGE_SIZE = 28
NUM_CLASSES = 10
SEED = 42
EPOCHS = 12
BATCH_SIZE = 128
