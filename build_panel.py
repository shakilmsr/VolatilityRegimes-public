"""Entry point: python build_panel.py --freq daily|monthly|both [--start --end --refresh]"""
from pipeline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
