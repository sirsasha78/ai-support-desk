from dataclasses import dataclass

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.config import Settings
from app.llm.errors import (
    LLMAccessError,
    LLMBalanceError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequestError,
    LLMTimeoutError,
)

Message = ChatCompletionMessageParam


@dataclass(frozen=True)
class LLMResult:
    """Результат одного запроса к LLM."""

    text: str | None
    model: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_id: str


class LLMClient:
    """Обёртка над OpenAI-клиентом для генерации ответов LLM."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = OpenAI(
            base_url=str(settings.base_url),
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )

    def generate(self, messages: list[Message]) -> LLMResult:
        try:
            return self._generate_once(messages)
        except openai.AuthenticationError as error:
            raise LLMAccessError(
                "Провайдер отклонил API-ключ.", error.request_id
            ) from error
        except openai.PermissionDeniedError as error:
            raise LLMAccessError(
                "Недостаточно прав для обращения к модели.", error.request_id
            ) from error
        except (
            openai.BadRequestError,
            openai.NotFoundError,
            openai.UnprocessableEntityError,
        ) as error:
            raise LLMRequestError(
                "Провайдер отклонил модель или параметры запроса.", error.request_id
            ) from error
        except openai.RateLimitError as error:
            raise LLMRateLimitError(
                "Достигнуто ограничение частоты или квоты.", error.request_id
            ) from error
        except openai.APITimeoutError as error:
            raise LLMTimeoutError(
                "Провайдер не ответил за отведенное время."
            ) from error
        except openai.APIConnectionError as error:
            raise LLMConnectionError("Не удалось соединиться с провайдером.") from error
        except openai.APIResponseValidationError as error:
            raise LLMProviderError(
                "Провайдер вернул ответ неожиданного формата."
            ) from error
        except openai.APIStatusError as error:
            if error.status_code == 402:
                raise LLMBalanceError(
                    "Недостаточно средств на балансе ProxyAPI.", error.request_id
                ) from error
            raise LLMProviderError(
                f"Провайдер вернул HTTP {error.status_code}", error.request_id
            ) from error
        except openai.APIError as error:
            raise LLMProviderError(
                "SDK сообщил о неизвестной ошибке провайдера."
            ) from error

    def _generate_once(self, messages: list[Message]) -> LLMResult:
        """Отправляет сообщения в Chat Completions API и возвращает результат."""

        response = self._client.chat.completions.create(
            model=self._settings.model,
            messages=messages,
            temperature=self._settings.temperature,
            max_completion_tokens=self._settings.max_output_tokens,
            reasoning_effort="none",
        )

        if not response.choices:
            raise LLMProviderError("Провайдер вернул ответ без вариантов продолжения.")

        choice = response.choices[0]
        usage = response.usage

        return LLMResult(
            text=choice.message.content,
            model=response.model,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            total_tokens=usage.total_tokens if usage is not None else None,
            response_id=response.id,
        )

    def close(self) -> None:
        self._client.close()
