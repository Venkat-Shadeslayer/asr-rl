"""ASR prompt construction for granite-speech.

granite-speech consumes a chat-formatted prompt where the audio is referenced by
the special ``<|audio|>`` placeholder token. The processor expands that token
into the correct number of audio embedding positions at call time.
"""

from __future__ import annotations

from typing import List, Dict

__all__ = [
    "DEFAULT_ASR_INSTRUCTION",
    "AUDIO_PLACEHOLDER",
    "DEFAULT_SYSTEM_PROMPT",
    "build_chat",
    "build_prompt_text",
]

# The instruction shown to the model. Kept configurable via PromptConfig / YAML.
DEFAULT_ASR_INSTRUCTION = "Transcribe the following audio into English text."

# granite-speech audio placeholder. The processor replaces this with the audio
# feature tokens. Do not change unless the model's processor changes.
AUDIO_PLACEHOLDER = "<|audio|>"

DEFAULT_SYSTEM_PROMPT = "You are Granite, developed by IBM. You are a helpful AI assistant."


def build_chat(
    instruction: str = DEFAULT_ASR_INSTRUCTION,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    audio_placeholder: str = AUDIO_PLACEHOLDER,
) -> List[Dict[str, str]]:
    """Build the chat message list for one ASR turn.

    The audio placeholder is prepended to the instruction in the user turn,
    which is the convention granite-speech expects.
    """
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": f"{audio_placeholder}{instruction}"})
    return messages


def build_prompt_text(processor, instruction: str = DEFAULT_ASR_INSTRUCTION,
                      system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                      audio_placeholder: str = AUDIO_PLACEHOLDER) -> str:
    """Render the chat into a single prompt string using the model's chat template.

    Raises a clear error if the processor/tokenizer lacks a chat template.
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    if not hasattr(tokenizer, "apply_chat_template"):
        raise RuntimeError(
            "The processor's tokenizer does not support apply_chat_template; "
            "the granite-speech prompting convention cannot be applied."
        )
    chat = build_chat(instruction=instruction, system_prompt=system_prompt,
                      audio_placeholder=audio_placeholder)
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
