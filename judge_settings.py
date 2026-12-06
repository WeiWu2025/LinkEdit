"""Read DeepSeek settings from the environment or an optional local .env file."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class JudgeSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str


def load_settings():
    env_file = Path(__file__).resolve().parent / ".env"
    local = dotenv_values(env_file) if env_file.is_file() else {}
    values = {**local, **os.environ}
    return JudgeSettings(
        api_key=values.get("DEEPSEEK_API_KEY") or "",
        base_url=values.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
        model=values.get("DEEPSEEK_JUDGE_MODEL") or "deepseek-v4.1",
    )
