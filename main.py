"""ProjectOil ETL and Econometrics 1 pipeline orchestrator."""
import argparse
import time
from typing import Dict, List, Optional

from src import econometrics, load, transform, viz
from src.extract import SOURCES
from src.logger import get_logger, setup_logging

log = get_logger(__name__)


def _extract_step(sources: Optional[List[str]] = None) -> Dict[str, bool]:
    selected = sources if sources else list(SOURCES.keys())
    results: Dict[str, bool] = {}
    for name in selected:
        try:
            SOURCES[name]()
            results[f"extract/{name}"] = True
        except Exception:  # noqa: BLE001 - one failing source must not halt the remaining sources
            log.exception("Extract/%s failed", name)
            results[f"extract/{name}"] = False
    return results


def run_pipeline(
    skip_extract: bool = False,
    sources: Optional[List[str]] = None,
    only_analysis: bool = False,
) -> Dict[str, bool]:
    setup_logging()
    t0 = time.perf_counter()
    results: Dict[str, bool] = {}

    if not only_analysis:
        if not skip_extract:
            log.info("=== 1. EXTRACT ===")
            results.update(_extract_step(sources))
        else:
            log.info("=== 1. EXTRACT SKIPPED (--skip-extract) ===")

        log.info("=== 2. TRANSFORM ===")
        for k, ok in transform.run_all().items():
            results[f"transform/{k}"] = ok

        log.info("=== 3. LOAD (SQLite) ===")
        try:
            results["load"] = load.load_data_to_sqlite()
        except Exception:  # noqa: BLE001
            log.exception("Load failed")
            results["load"] = False
    else:
        log.info("=== EXTRACT/TRANSFORM/LOAD SKIPPED (--only-analysis) ===")

    log.info("=== 4. ECONOMETRICS ===")
    try:
        results["econometrics"] = econometrics.run_tests()
    except Exception:  # noqa: BLE001
        log.exception("Econometrics failed")
        results["econometrics"] = False

    log.info("=== 5. VISUALIZATION ===")
    try:
        results["viz"] = viz.plot_all()
    except Exception:  # noqa: BLE001
        log.exception("Visualization failed")
        results["viz"] = False

    elapsed = time.perf_counter() - t0
    ok_n = sum(results.values())
    log.info("=== SUMMARY (%d/%d steps succeeded, %.2fs) ===", ok_n, len(results), elapsed)
    for step, status in results.items():
        log.info("  %-24s %s", step, "OK" if status else "FAILED / SKIPPED")
    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ProjectOil ETL & Econometrics 1 Pipeline")
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip external data extraction (run using local data/raw and cached processed CSVs)",
    )
    parser.add_argument(
        "--only-analysis",
        action="store_true",
        help="Run only econometric tests and visualizations (requires data/processed to exist)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(SOURCES.keys()),
        help="Extract only the specified sources (e.g., --sources jodi eia epdk)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    results = run_pipeline(
        skip_extract=args.skip_extract,
        sources=args.sources,
        only_analysis=args.only_analysis,
    )
    ok = results.get("econometrics", False) and results.get("viz", False)
    if not args.only_analysis:
        ok = ok and results.get("transform/global", False) and results.get("load", False)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())