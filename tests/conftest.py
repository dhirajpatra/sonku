import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture()
def rt(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SONKU_HEADLESS", "true")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    monkeypatch.setenv("DECISION_USE_LLM", "false")
    monkeypatch.setenv("REDIS_ENABLED", "false")  # hermetic tests: in-process cache, no server needed
    monkeypatch.setenv("SEARCH_ENABLED", "false")  # search tests opt back in per-test (with mocked HTTP)
    monkeypatch.setenv("AGE_ESTIMATE", "false")  # age tests opt back in per-test (estimation is a background LLM call)
    monkeypatch.setenv("GEMINI_API_KEY", "")  # hermetic: Gemini tests set their own key per-test
    from app.config import Settings
    from app.runtime import Runtime

    runtime = Runtime(Settings.from_env())
    yield runtime
    runtime.store.close()
