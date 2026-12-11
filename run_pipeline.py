"""Run the full pipeline: python run_pipeline.py [path/to/raw_file]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import cleaning, eda_stats, forecast, segment  # noqa: E402

if __name__ == "__main__":
    cleaning.main(sys.argv[1] if len(sys.argv) > 1 else None)
    eda_stats.main(); forecast.main(); segment.main()
