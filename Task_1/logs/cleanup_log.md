# Project reorganisation log

No data file was deleted. Legacy files were moved before the unified pipeline was run.

| Original path | New path | Reason |
|---|---|---|
| `analyze_fremont.py` | `Task_1/archive_old/legacy_code/analyze_fremont.py` | Superseded by the single integrated `Task_1/code/run_task1.py`. |
| `decision_analysis.py` | `Task_1/archive_old/legacy_code/decision_analysis.py` | Superseded by the single integrated pipeline. |
| `outputs/report_v1.pdf` | `Task_1/reports/report_v1.pdf` | Prior report retained in the requested report location. |
| `outputs/*` (remaining legacy output files) | `Task_1/archive_old/legacy_outputs/*` | Superseded analysis output; preserved for traceability. |
| `pyproject.toml` | `Task_1/code/pyproject.toml` | Moved to reproducible-code location. |
| `uv.lock` | `Task_1/code/uv.lock` | Moved to reproducible-code location. |

## Raw source exception

`Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv` at the repository root was held open by another Windows process, so Windows denied a move. A byte-for-byte working copy was made at `Data/raw/Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv`; the unified pipeline reads that copy. The root original remains unchanged and should be moved into `Data/raw/` once its external lock is released. The two same-named files are expected duplicates; the raw-folder copy is the canonical pipeline input.

The final inventory confirms the duplicate: both files have SHA-256 beginning `9c439e3f89c5c79ccac29db3ba10b3e0` and size 4,955,807 bytes. A final move retry was denied by the same external Windows file lock.
