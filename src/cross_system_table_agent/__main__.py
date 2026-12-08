from __future__ import annotations

if __name__ == "__main__":
    # PyInstaller's multiprocessing child command must be diverted before
    # importing PySide, pandas, the service graph, or application state.
    import multiprocessing

    multiprocessing.freeze_support()

    from cross_system_table_agent.app import main

    raise SystemExit(main())
