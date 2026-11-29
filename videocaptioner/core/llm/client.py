"""Unified LLM client for the application."""

import os
import threading
from typing import Any, List, Optional
from urllib.parse import urlparse, urlunparse

import openai
from openai import OpenAI
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from videocaptioner.core.utils.cache import get_llm_cache, memoize
from videocaptioner.core.utils.logger import setup_logger

from .request_logger import create_logging_http_client, log_llm_response

_global_client: Optional[OpenAI] = None
_client_lock = threading.Lock()

logger = setup_logger("llm_client")


def is_deepseek_api(base_url: str) -> bool:
    """Return whether *base_url* points to DeepSeek's official API."""
    return urlparse(base_url).hostname == "api.deepseek.com"


def is_zhipu_api(base_url: str) -> bool:
    """Return whether *base_url* points to Zhipu AI's official API."""
    return urlparse(base_url).hostname == "open.bigmodel.cn"


def is_aliyun_bailian_api(base_url: str) -> bool:
    """Return whether *base_url* points to Alibaba Cloud Model Studio (Bailian).

    Both the legacy DashScope domains and the workspace-specific Model Studio
    domains are recognized.
    """
    hostname = urlparse(base_url).hostname or ""
    return (
        hostname.startswith("dashscope") and hostname.endswith(".aliyuncs.com")
    ) or hostname.endswith(".maas.aliyuncs.com")


def get_provider_request_kwargs(base_url: str, model: str = "") -> dict[str, Any]:
    """Return provider-specific parameters for OpenAI-compatible requests.

    DeepSeek enables thinking mode by default.  Subtitle translation does not
    need chain-of-thought output, so explicitly turn it off to avoid consuming
    reasoning tokens.  ``extra_body`` is required because this is an
    OpenAI-compatible extension rather than an OpenAI Chat Completions field.

    GLM-5.3 and GLM-5.3-Flash require thinking mode, so those models use their
    lowest supported reasoning effort.  Other GLM models listed by Zhipu as
    supporting disabled thinking have it turned off.

    Qwen models on Alibaba Cloud Model Studio (Bailian) also enable thinking by
    default.  Bailian uses ``enable_thinking`` for hybrid-thinking models, so it
    is disabled there as well.
    """
    if is_deepseek_api(base_url):
        return {"extra_body": {"thinking": {"type": "disabled"}}}

    if is_aliyun_bailian_api(base_url):
        return {"extra_body": {"enable_thinking": False}}

    model_name = model.lower()
    if is_zhipu_api(base_url):
        if model_name.startswith("glm-5.3"):
            return {
                "extra_body": {"thinking": {"type": "enabled"}},
                "reasoning_effort": "low",
            }
        if model_name.startswith("glm-5.2"):
            return {"reasoning_effort": "none"}
        if (
            model_name.startswith(("glm-5.1", "glm-4.6", "glm-4.5"))
            and not model_name.startswith("glm-4.5v")
        ) or model_name in {"glm-5", "glm-5-turbo", "glm-5v-turbo"}:
            return {"extra_body": {"thinking": {"type": "disabled"}}}

    return {}


def normalize_base_url(base_url: str) -> str:
    """Normalize API base URL by ensuring /v1 suffix when needed."""
    url = base_url.strip()
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")

    if not path:
        path = "/v1"

    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )

    return normalized


def get_llm_client() -> OpenAI:
    """Get global LLM client instance (thread-safe singleton)."""
    global _global_client

    if _global_client is None:
        with _client_lock:
            if _global_client is None:
                base_url = os.getenv("OPENAI_BASE_URL", "").strip()
                base_url = normalize_base_url(base_url)
                api_key = os.getenv("OPENAI_API_KEY", "").strip()

                if not base_url or not api_key:
                    raise ValueError(
                        "OPENAI_BASE_URL and OPENAI_API_KEY environment variables must be set"
                    )

                _global_client = OpenAI(
                    base_url=base_url,
                    api_key=api_key,
                    http_client=create_logging_http_client(),
                )

    return _global_client


def before_sleep_log(retry_state: RetryCallState) -> None:
    logger.warning(
        "Rate Limit Error, sleeping and retrying... Please lower your thread concurrency or use better OpenAI API."
    )


@retry(
    stop=stop_after_attempt(10),
    wait=wait_random_exponential(multiplier=1, min=5, max=60),
    retry=retry_if_exception_type(openai.RateLimitError),
    before_sleep=before_sleep_log,
)
def _call_llm_api(
    messages: List[dict],
    model: str,
    temperature: float = 1,
    **kwargs: Any,
) -> Any:
    """实际调用 LLM API（带重试）"""
    client = get_llm_client()
    base_url = os.getenv("OPENAI_BASE_URL", "")
    provider_kwargs = get_provider_request_kwargs(base_url, model)

    # Keep any caller-supplied OpenAI-compatible extensions while ensuring the
    # provider's cost-saving thinking configuration takes precedence.
    request_kwargs = dict(kwargs)
    if provider_kwargs:
        if "extra_body" in provider_kwargs:
            extra_body = dict(request_kwargs.pop("extra_body", {}))
            extra_body.update(provider_kwargs["extra_body"])
            request_kwargs["extra_body"] = extra_body
        request_kwargs.update(
            {
                key: value
                for key, value in provider_kwargs.items()
                if key != "extra_body"
            }
        )

    response = client.chat.completions.create(
        model=model,
        messages=messages,  # pyright: ignore[reportArgumentType]
        temperature=temperature,
        **request_kwargs,
    )

    # 记录响应内容
    log_llm_response(response)

    return response


@memoize(get_llm_cache(), expire=3600, typed=True)
def call_llm(
    messages: List[dict],
    model: str,
    temperature: float = 1,
    **kwargs: Any,
) -> Any:
    """Call LLM API with automatic caching."""
    response = _call_llm_api(messages, model, temperature, **kwargs)

    if not (
        response
        and hasattr(response, "choices")
        and response.choices
        and len(response.choices) > 0
        and hasattr(response.choices[0], "message")
        and response.choices[0].message.content
    ):
        raise ValueError("Invalid OpenAI API response: empty choices or content")

    return response
