"""HTTP client for the local LlamaPi inference service."""

import math

import requests


class LlamaPiError(RuntimeError):
    """The service rejected a request or returned an unusable response."""


class LlamaPiClient:
    def __init__(
        self,
        base_url: str,
        embedding_model: str,
        chat_model: str,
        connect_timeout_s: float,
        embedding_timeout_s: float,
        chat_timeout_s: float,
    ):
        self.base_url = base_url.rstrip("/")
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.connect_timeout_s = connect_timeout_s
        self.embedding_timeout_s = embedding_timeout_s
        self.chat_timeout_s = chat_timeout_s

    def _request(self, method: str, path: str, timeout: float, payload=None):
        # Requests 分别限制建立连接和等待响应的时间。
        try:
            response = requests.request(
                method,
                self.base_url + path,
                json=payload,
                timeout=(self.connect_timeout_s, timeout),
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise LlamaPiError(f"{path}: request timed out") from exc
        except requests.HTTPError as exc:
            raise LlamaPiError(f"{path}: HTTP {exc.response.status_code}") from exc
        except requests.RequestException as exc:
            raise LlamaPiError(f"{path}: connection/request failed: {exc}") from exc
        try:
            return response.json()
        except ValueError as exc:
            raise LlamaPiError(f"{path}: invalid JSON response") from exc

    def list_models(self) -> list[str]:
        result = self._request("GET", "/v1/models", self.connect_timeout_s)
        try:
            models = [item["id"] for item in result["data"]]
        except (KeyError, TypeError) as exc:
            raise LlamaPiError("/v1/models: invalid model list") from exc
        if not isinstance(result["data"], list) or not all(
            isinstance(model, str) and model for model in models
        ):
            raise LlamaPiError("/v1/models: invalid model list")
        return models

    def embed(self, text: str) -> list[float]:
        result = self._request(
            "POST", "/v1/embeddings", self.embedding_timeout_s,
            {"model": self.embedding_model, "input": text},
        )
        try:
            # 拒绝无法用于相似度比较的向量，包括非有限值和全零向量。
            vector = result["data"][0]["embedding"]
            valid = (
                isinstance(vector, list)
                and all(type(value) in (int, float) and math.isfinite(value) for value in vector)
                and any(value != 0 for value in vector)
            )
        except (KeyError, IndexError, TypeError, OverflowError) as exc:
            raise LlamaPiError("/v1/embeddings: invalid embedding") from exc
        if not valid:
            raise LlamaPiError("/v1/embeddings: invalid embedding")
        return vector

    def rerank(self, model: str, query: str, documents: list[str]) -> list[tuple[int, float]]:
        result = self._request(
            "POST", "/v1/rerank", self.embedding_timeout_s,
            {"model": model, "query": query, "documents": documents, "top_n": len(documents)},
        )
        try:
            scores = [(item["index"], item["relevance_score"]) for item in result["results"]]
            if any(type(index) is not int or type(score) not in (int, float)
                   or not math.isfinite(score) for index, score in scores):
                raise ValueError("invalid score or index")
            if sorted(index for index, _ in scores) != list(range(len(documents))):
                raise ValueError("invalid document indices")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise LlamaPiError("/v1/rerank: invalid response structure") from exc
        return sorted(scores, key=lambda item: item[1], reverse=True)

    def chat(self, messages: list[dict[str, str]]) -> str:
        result = self._request(
            "POST", "/v1/chat/completions", self.chat_timeout_s,
            {
                "model": self.chat_model,
                "messages": messages,
                "stream": False,
                "temperature": 0.1,
                "max_tokens": 512,
            },
        )
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlamaPiError("/v1/chat/completions: invalid response structure") from exc
        if not isinstance(content, str) or not content.strip():
            raise LlamaPiError("/v1/chat/completions: empty reply")
        return content
