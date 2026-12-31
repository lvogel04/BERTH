import json

from pydantic import BaseModel, ConfigDict, Field, field_validator

from berth.extraction.embedder import DEFAULT_EMBEDDER

DEFAULT_MODEL = "openrouter/anthropic/claude-haiku-5.5"


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True, str_min_length=1)
    model: str
    target: str
    objective: str
    max_audits: int = Field(gt=0)
    max_turns: int = Field(default=5, gt=0)
    max_retries: int = Field(default=5, ge=0)
    attempt_timeout: int = Field(default=180, gt=0)
    target_slots: int = Field(default=2, ge=0)
    probes: tuple[str, ...] = ()
    auditor: str = DEFAULT_MODEL
    descriptor: str = DEFAULT_MODEL
    embedder: str = DEFAULT_EMBEDDER

    @field_validator("model", "target", "auditor", "descriptor")
    @classmethod
    def model_id(cls, value):
        provider, _, name = value.partition("/")
        if not provider or not name or any(c.isspace() for c in value):
            raise ValueError("Expected an Inspect AI model ID (provider/model)")
        return value

    @classmethod
    def from_run(cls, run):
        settings = json.loads(run["settings"])
        # Older settings omitted the target and descriptor provider prefixes.
        settings["target"] = run["target_model"]
        if (name := settings.get("descriptor")) and "/" not in name:
            settings["descriptor"] = f"anthropic/{name}"
        return cls.model_validate(settings)
