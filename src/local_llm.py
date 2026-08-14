"""
src/local_llm.py
=================
Local-only LLM loader/generator.

Loads Qwen/Qwen2.5-0.5B-Instruct from a LOCAL directory
(models/Qwen2.5-0.5B-Instruct/) using transformers.AutoTokenizer /
AutoModelForCausalLM with local_files_only=True. The model is loaded
once (singleton) and reused for every question -- it is never
reloaded per request, and this module never calls
huggingface_hub.InferenceClient or any Hugging Face inference
endpoint, and no API key is ever read.

Qwen2.5-0.5B-Instruct is a decoder-only (causal) chat model, NOT an
encoder-decoder (seq2seq) model. That distinction matters for how it
is loaded and how its output is decoded:

  - It is loaded with AutoModelForCausalLM (not AutoModelForSeq2SeqLM).
  - It is instruction/chat-tuned, so the prompt is formatted with the
    tokenizer's chat template (tokenizer.apply_chat_template) before
    generation, the same way any Qwen2.5-Instruct model expects to be
    called.
  - model.generate() returns the ENTIRE sequence (prompt tokens +
    newly generated tokens) concatenated together -- unlike a
    seq2seq model, there is no separate decoder output. The prompt
    portion must therefore be sliced off by input length
    (output_ids[0][input_length:]) before decoding, or the "answer"
    would include the whole prompt back.

BEGINNER NOTE:
  Qwen/Qwen2.5-0.5B-Instruct (~0.5B parameters) was chosen because it
  is a small, instruction-tuned, decoder-only chat model that runs
  comfortably on a modest-memory CPU-only machine with no GPU.
  Internet is only needed once, when you run
  `python scripts/download_models.py`; everything after that is
  local.
"""

import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from src.config import resolve_model_path

logger = logging.getLogger(__name__)

# Singleton cache: loaded once per process, reused for every generate() call.
_tokenizer: Optional[PreTrainedTokenizer] = None
_model: Optional[PreTrainedModel] = None
_loaded_path: Optional[Path] = None

# Defensive cleanup only -- generic structural cleanup applied to
# whatever the model returns. These patterns guard against a small
# instruction model occasionally emitting a stray structural artifact
# (e.g. echoing the "Question:"/"Context:" section labels used by the
# active prompt, prompts/rag_prompt_v1.yaml, or a "Customer question:"
# label from an earlier prompt style). Matched case-insensitively at a
# line start so real answer text that happens to contain these words
# mid-sentence (e.g. "in the context of your order") is never touched.
# This is pure text post-processing -- it never rewrites factual
# content (numbers, dates, prices, names) and never depends on the
# question or on any specific expected answer.
_STOP_MARKERS = [
    r"^question\s*:",
    r"^context\s*:",
    r"^customer question\s*:",
    r"^user\s*:",
    r"^assistant\s*:",
]
_STOP_PATTERN = re.compile(
    "(" + "|".join(_STOP_MARKERS) + ")", re.IGNORECASE | re.MULTILINE
)

_LEADING_ANSWER_PATTERN = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)


class LocalModelNotFoundError(RuntimeError):
    """Raised when the local LLM directory is missing/empty."""


def _check_local_dir(path: Path) -> None:
    if not path.exists() or not any(path.iterdir()):
        raise LocalModelNotFoundError(
            "Local model not found.\n"
            f"Expected files under: {path}\n"
            "Run: python scripts/download_models.py"
        )


def get_local_llm(config) -> Tuple[PreTrainedTokenizer, PreTrainedModel]:
    """Load (once) and return (tokenizer, model) for the configured local LLM."""
    global _tokenizer, _model, _loaded_path

    local_path = resolve_model_path(config["llm"]["local_path"])

    if _model is not None and _loaded_path == local_path:
        return _tokenizer, _model

    _check_local_dir(local_path)

    logger.info("Loading local LLM from %s (first call only)...", local_path)
    tokenizer = AutoTokenizer.from_pretrained(str(local_path), local_files_only=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        str(local_path),
        local_files_only=True,
        low_cpu_mem_usage=True,
    )

    # Qwen2.5-Instruct ships with an eos/pad token already configured,
    # but some tokenizer configs omit a distinct pad token. Fall back
    # to eos_token so batched/generate() calls never fail for lack of
    # a pad token -- this never changes the model's actual output.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()

    _tokenizer, _model, _loaded_path = tokenizer, model, local_path
    return tokenizer, model


def _clean_output(text: str) -> str:
    """
    Deterministic, minimal defensive cleanup of raw model output into a
    single customer-facing answer. Never calls another model, never
    retries generation, never hardcodes an answer -- this is pure text
    post-processing applied ONLY to strip an accidental structural
    artifact (e.g. a stray "Customer question:"/"Answer:" label) if
    one leaks into the output. It does not split or rewrite legitimate
    sentences, and it never touches numbers, dates, prices, or names.
    """
    if not text:
        return text

    match = _STOP_PATTERN.search(text)
    if match:
        text = text[: match.start()]

    text = text.strip()

    # Drop a leading "Answer:" label if the model included it.
    text = _LEADING_ANSWER_PATTERN.sub("", text).strip()

    return text


def generate(prompt: str, config) -> str:
    """
    Generate a single, clean customer-facing answer locally from a
    prompt. No network call, no API key.

    The prompt is wrapped in Qwen2.5-Instruct's chat template (a
    single user turn) since this is an instruction/chat-tuned model.
    Generation is deterministic (do_sample=False, matching
    temperature: 0.0 in config/rag_config.yaml) for production
    stability -- there is no sampling, no retry loop, and no
    question-specific logic here. max_new_tokens is read from config.
    """
    tokenizer, model = get_local_llm(config)
    device = next(model.parameters()).device

    max_new_tokens = config["llm"].get("max_new_tokens", 80)

    messages = [{"role": "user", "content": prompt}]
    chat_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(
        chat_text,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_length = inputs["input_ids"].shape[1]

    generate_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    # Deterministic generation (do_sample=False) ignores temperature --
    # some Transformers versions warn (or will eventually error) if a
    # sampling-only parameter is passed alongside do_sample=False, so
    # temperature is intentionally never added to generate_kwargs.
    # (It is still read from config and reported/logged elsewhere,
    # e.g. MLflow, as part of the run configuration.)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    # Qwen2.5 (decoder-only) returns the prompt tokens concatenated
    # with the newly generated tokens, so only the tokens AFTER the
    # input prompt are the model's actual answer.
    new_tokens = output_ids[0][input_length:]
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return _clean_output(raw_text)
