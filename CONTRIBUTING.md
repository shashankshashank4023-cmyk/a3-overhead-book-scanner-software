# Contributing to A3 Overhead Book Scanner Software

Contributions, bug reports, and computer-vision tuning ideas are welcome!

## Local Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

## Running Tests & Checks
```powershell
$env:QT_QPA_PLATFORM = "offscreen"
pytest -v test_suite.py
ruff check .
```

## Pull Request Guidelines
1. Fork the repository and branch from `main`.
2. Keep changes focused and add/update tests in `test_suite.py` for vision, PDF, session, or UI behavior.
3. Do not commit `.db`, `sessions/`, `dist/`, `build/`, or sample scanned private documents.
4. Confirm both Windows and Linux headless GitHub Actions CI checks pass.
