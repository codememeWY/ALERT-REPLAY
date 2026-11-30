from unittest.mock import Mock

import pytest
import requests

from ai_ems.providers.llamapi import LlamaPiClient, LlamaPiError


@pytest.fixture
def client():
    return LlamaPiClient("http://localhost:9265", "embed", "chat", 3, 30, 90)


@pytest.fixture
def request_mock(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(requests, "request", mock)
    return mock


def test_model_list(client, request_mock):
    request_mock.return_value.json.return_value = {"data": [{"id": "embed"}, {"id": "chat"}]}
    assert client.list_models() == ["embed", "chat"]


def test_valid_embedding(client, request_mock):
    request_mock.return_value.json.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
    assert client.embed("过温") == [0.1, 0.2]
    request_mock.assert_called_once_with(
        "POST", "http://localhost:9265/v1/embeddings",
        json={"model": "embed", "input": "过温"}, timeout=(3, 30),
    )


@pytest.mark.parametrize("vector", [[], [0], [float("nan")], [True], ["1"]])
def test_invalid_embedding(client, request_mock, vector):
    request_mock.return_value.json.return_value = {"data": [{"embedding": vector}]}
    with pytest.raises(LlamaPiError, match="invalid embedding"):
        client.embed("过温")


@pytest.mark.parametrize("content", ["待确认", "  "])
def test_chat_content(client, request_mock, content):
    request_mock.return_value.json.return_value = {"choices": [{"message": {"content": content}}]}
    if content.strip():
        assert client.chat([]) == content
    else:
        with pytest.raises(LlamaPiError, match="empty reply"):
            client.chat([])


def test_timeout(client, request_mock):
    request_mock.side_effect = requests.Timeout()
    with pytest.raises(LlamaPiError, match="timed out"):
        client.list_models()


def test_http_error(client, request_mock):
    response = requests.Response()
    response.status_code = 404
    request_mock.return_value = response
    with pytest.raises(LlamaPiError, match="HTTP 404"):
        client.chat([])


def test_probe_loads_only_missing_model(client, monkeypatch):
    from scripts import probe_models

    client.list_models = Mock(side_effect=[["embed"], ["embed", "chat"]])
    run = Mock()
    monkeypatch.setattr(probe_models.subprocess, "run", run)
    probe_models.ensure_models(
        client, {"chat": {"model": "qwen3.5:4b", "platform": "rknn3/rk1828"}}
    )
    run.assert_called_once_with(
        ["llamapi", "load", "qwen3.5:4b", "--platform", "rknn3/rk1828"],
        check=True, timeout=180, stdin=probe_models.subprocess.DEVNULL,
    )
