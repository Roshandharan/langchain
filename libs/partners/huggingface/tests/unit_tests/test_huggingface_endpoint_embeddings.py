"""Tests for HuggingFaceEndpointEmbeddings client construction (no HF API calls)."""

from unittest.mock import MagicMock, patch

from langchain_huggingface.embeddings.huggingface_endpoint import (
    HuggingFaceEndpointEmbeddings,
)


@patch("huggingface_hub.AsyncInferenceClient")
@patch("huggingface_hub.InferenceClient")
def test_default_bill_to_and_headers_are_none(
    mock_inference_client: MagicMock,
    mock_async_client: MagicMock,
) -> None:
    """By default, no `bill_to` or extra `headers` are sent."""
    mock_inference_client.return_value = MagicMock()
    mock_async_client.return_value = MagicMock()

    HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-mpnet-base-v2",
        huggingfacehub_api_token="hf_xxx",  # noqa: S106
    )

    call_kwargs = mock_inference_client.call_args[1]
    assert call_kwargs.get("bill_to") is None
    assert call_kwargs.get("headers") is None

    async_call_kwargs = mock_async_client.call_args[1]
    assert async_call_kwargs.get("bill_to") is None
    assert async_call_kwargs.get("headers") is None


@patch("huggingface_hub.AsyncInferenceClient")
@patch("huggingface_hub.InferenceClient")
def test_bill_to_and_additional_headers_are_passed_through(
    mock_inference_client: MagicMock,
    mock_async_client: MagicMock,
) -> None:
    """`bill_to` and `additional_headers` reach both the sync and async clients."""
    mock_inference_client.return_value = MagicMock()
    mock_async_client.return_value = MagicMock()

    HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-mpnet-base-v2",
        huggingfacehub_api_token="hf_xxx",  # noqa: S106
        bill_to="my-org",
        additional_headers={"X-Custom-Header": "value"},
    )

    call_kwargs = mock_inference_client.call_args[1]
    assert call_kwargs.get("bill_to") == "my-org"
    assert call_kwargs.get("headers") == {"X-Custom-Header": "value"}

    async_call_kwargs = mock_async_client.call_args[1]
    assert async_call_kwargs.get("bill_to") == "my-org"
    assert async_call_kwargs.get("headers") == {"X-Custom-Header": "value"}
