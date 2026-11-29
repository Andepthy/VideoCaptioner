from unittest.mock import MagicMock, patch

from videocaptioner.core.llm.client import (
    _call_llm_api,
    get_provider_request_kwargs,
    is_aliyun_bailian_api,
    is_deepseek_api,
    is_zhipu_api,
)


def test_identifies_official_deepseek_api_only():
    assert is_deepseek_api("https://api.deepseek.com/v1")
    assert not is_deepseek_api("https://api.siliconflow.cn/v1")
    assert not is_deepseek_api("https://api.openai.com/v1")


def test_deepseek_request_disables_thinking():
    assert get_provider_request_kwargs("https://api.deepseek.com/v1") == {
        "extra_body": {"thinking": {"type": "disabled"}}
    }


def test_other_providers_receive_no_deepseek_parameters():
    assert get_provider_request_kwargs("https://api.openai.com/v1") == {}


def test_identifies_official_zhipu_api_only():
    assert is_zhipu_api("https://open.bigmodel.cn/api/paas/v4")
    assert not is_zhipu_api("https://api.openai.com/v1")


def test_glm_53_uses_lowest_supported_reasoning_effort():
    assert get_provider_request_kwargs(
        "https://open.bigmodel.cn/api/paas/v4", "GLM-5.3-FLASH"
    ) == {
        "extra_body": {"thinking": {"type": "enabled"}},
        "reasoning_effort": "low",
    }


def test_glm_52_disables_reasoning_with_supported_effort():
    assert get_provider_request_kwargs(
        "https://open.bigmodel.cn/api/paas/v4", "glm-5.2"
    ) == {"reasoning_effort": "none"}


def test_glm_51_disables_thinking():
    assert get_provider_request_kwargs(
        "https://open.bigmodel.cn/api/paas/v4", "glm-5.1"
    ) == {"extra_body": {"thinking": {"type": "disabled"}}}


def test_identifies_official_aliyun_bailian_api_only():
    assert is_aliyun_bailian_api(
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    assert is_aliyun_bailian_api(
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )
    assert is_aliyun_bailian_api(
        "https://ws-abc123.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    )
    assert not is_aliyun_bailian_api("https://api.openai.com/v1")
    assert not is_aliyun_bailian_api("https://api.deepseek.com/v1")
    assert not is_aliyun_bailian_api("https://api.siliconflow.cn/v1")


def test_aliyun_bailian_disables_thinking():
    assert get_provider_request_kwargs(
        "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3.5-plus"
    ) == {"extra_body": {"enable_thinking": False}}


@patch("videocaptioner.core.llm.client.get_llm_client")
@patch.dict("os.environ", {"OPENAI_BASE_URL": "https://api.deepseek.com/v1"})
def test_call_llm_passes_disabled_thinking_mode(mock_get_llm_client):
    mock_client = MagicMock()
    mock_get_llm_client.return_value = mock_client

    _call_llm_api(messages=[{"role": "user", "content": "test"}], model="deepseek-chat")

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


@patch("videocaptioner.core.llm.client.get_llm_client")
@patch.dict(
    "os.environ",
    {"OPENAI_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1"},
)
def test_call_llm_disables_thinking_for_aliyun_bailian(mock_get_llm_client):
    mock_client = MagicMock()
    mock_get_llm_client.return_value = mock_client

    _call_llm_api(messages=[{"role": "user", "content": "test"}], model="qwen3.5-plus")

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"enable_thinking": False}


@patch("videocaptioner.core.llm.client.get_llm_client")
@patch.dict("os.environ", {"OPENAI_BASE_URL": "https://open.bigmodel.cn/api/paas/v4"})
def test_call_llm_uses_low_reasoning_effort_for_glm_53(mock_get_llm_client):
    mock_client = MagicMock()
    mock_get_llm_client.return_value = mock_client

    _call_llm_api(
        messages=[{"role": "user", "content": "test"}], model="glm-5.3-flash"
    )

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert kwargs["reasoning_effort"] == "low"
