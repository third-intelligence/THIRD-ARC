from typing import Type, cast

from dotenv import load_dotenv

from .agent import Agent, Playback
from .recorder import Recorder
from .swarm import Swarm
from .templates.perception_official_text import PerceptionOfficialText  # Opus5, Gemma4 31B
from .templates.perception_qwenmax_text import PerceptionQwenMaxText  # Qwen3.8-Max
from .templates.perception_qwen27b_text import PerceptionQwen27bText  # Qwen3.8-27B

load_dotenv()

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    cls.__name__.lower(): cast(Type[Agent], cls)
    for cls in Agent.__subclasses__()
    if cls.__name__ != "Playback"
}

# add all the recording files as valid agent names
for rec in Recorder.list():
    AVAILABLE_AGENTS[rec] = Playback

__all__ = [
    "Swarm",
    "PerceptionOfficialText",
    "PerceptionQwenMaxText",
    "PerceptionQwen27bText",
    "Agent",
    "Recorder",
    "Playback",
    "AVAILABLE_AGENTS",
]
