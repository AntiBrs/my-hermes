from __future__ import annotations

from pathlib import Path

import pytest

from hermes.config import Settings
from hermes.prompts import build_system_prompt


def test_defaults_without_any_environment(tmp_path: Path) -> None:
    settings = Settings.from_env({}, root=tmp_path)
    assert settings.workspace_dir == (tmp_path / "workspace").resolve()
    assert settings.data_dir == (tmp_path / "data").resolve()
    assert settings.model == "openai/gpt-oss-120b"
    assert settings.memory_file == settings.data_dir / "MEMORY.md"


def test_environment_overrides(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "HERMES_MODEL": "other-model",
            "HERMES_WORKSPACE": str(tmp_path / "ws"),
            "HERMES_MAX_STEPS": "5",
            "HERMES_REASONING_EFFORT": "",
        },
        root=tmp_path,
    )
    assert settings.model == "other-model"
    assert settings.workspace_dir == (tmp_path / "ws").resolve()
    assert settings.max_agent_steps == 5
    assert settings.reasoning_effort is None


def test_provider_selects_a_default_model_and_effort(tmp_path: Path) -> None:
    claude = Settings.from_env({"HERMES_PROVIDER": "anthropic"}, root=tmp_path)
    assert (claude.provider, claude.model, claude.reasoning_effort) == (
        "anthropic",
        "claude-opus-5-5",
        "medium",
    )

    local = Settings.from_env(
        {
            "HERMES_PROVIDER": "openai",
            "HERMES_MODEL": "qwen3:8b",
            "OPENAI_BASE_URL": "http://localhost:11434/v1",
        },
        root=tmp_path,
    )
    assert local.reasoning_effort is None
    assert local.openai_base_url == "http://localhost:11434/v1"


def test_openai_provider_requires_a_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HERMES_MODEL must be set"):
        Settings.from_env({"HERMES_PROVIDER": "openai"}, root=tmp_path)


def test_unknown_provider_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HERMES_PROVIDER must be one of"):
        Settings.from_env({"HERMES_PROVIDER": "skynet"}, root=tmp_path)


def test_overrides_win_over_the_environment(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {"HERMES_MODEL": "from-env"}, root=tmp_path, overrides={"HERMES_MODEL": "from-flag"}
    )
    assert settings.model == "from-flag"


def test_missing_credentials_are_reported_clearly() -> None:
    from hermes.llm.base import LLMError
    from hermes.llm.factory import create_llm

    with pytest.raises(LLMError, match="GROQ_API_KEY is not set"):
        create_llm("groq", "m", env={})
    with pytest.raises(LLMError, match="OPENAI_API_KEY is not set"):
        create_llm("openai", "m", env={})


def test_invalid_numbers_name_the_variable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HERMES_MAX_STEPS"):
        Settings.from_env({"HERMES_MAX_STEPS": "many"}, root=tmp_path)


def test_skill_files_with_braces_do_not_break_the_prompt(tmp_path: Path) -> None:
    (tmp_path / "json.md").write_text('Return {"key": "value"}', encoding="utf-8")
    prompt = build_system_prompt(tmp_path)
    assert 'Return {"key": "value"}' in prompt


def test_missing_skills_directory(tmp_path: Path) -> None:
    assert "No skills are installed." in build_system_prompt(tmp_path / "missing")
