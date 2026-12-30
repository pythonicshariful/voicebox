"""Bengali is a generation option for OmniVoice, not a global engine capability.

OmniVoice covers 600+ languages including Bengali (``bn``), but Voicebox only
advertised the shared profile-language set. This mirrors the Slovene widening:
generation (and /speak, which queues a generation) accept ``bn``, only
OmniVoice claims to speak it, and the voice-profile / transcription contracts
are unchanged.
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.backends import get_tts_model_configs
from backend.models import (
    GenerationRequest,
    SpeakRequest,
    TranscriptionRequest,
    VoiceProfileCreate,
)
from backend.services.engine_capabilities import check_generation_controls


def test_bengali_is_an_omnivoice_generation_option():
    data = GenerationRequest(
        profile_id="profile", text="আসসালামু আলাইকুম, কেমন আছেন?", language="bn"
    )
    engines = {
        config.engine for config in get_tts_model_configs() if data.language in config.languages
    }
    assert engines == {"omnivoice"}

    controls = dict(
        model_size=None,
        language=data.language,
        instruct=None,
        personality=False,
        profile=SimpleNamespace(personality=None),
    )
    check_generation_controls(engine="omnivoice", **controls)
    with pytest.raises(ValueError, match="can't speak language 'bn'"):
        check_generation_controls(engine="qwen", **controls)


def test_bengali_is_accepted_by_speak():
    # /speak queues a generation, so it accepts every generation language.
    assert SpeakRequest(text="ধন্যবাদ।", language="bn").language == "bn"
    assert SpeakRequest(text="Hvala.", language="sl").language == "sl"


def test_bengali_generation_does_not_change_other_language_contracts():
    with pytest.raises(ValidationError):
        VoiceProfileCreate(name="Profile", language="bn")
    with pytest.raises(ValidationError):
        TranscriptionRequest(language="bn")
    with pytest.raises(ValidationError):
        GenerationRequest(profile_id="profile", text="Hello.", language="xx")
