from time import perf_counter

import openai
from openai.types.chat import ChatCompletionMessageParam
from pydantic import ValidationError

from app.config import Settings
from app.llm.client import LLMClient, LLMResult

SYSTEM_INSTRUCTION = (
    "Ты помогаешь оператору службы поддержки. "
    "Кратко пересказывай обращение одним предложением. "
    "Используй только факты из обращения. "
    "Не придумывай суммы, даты, причины и действия. "
    "Если данных недостаточно, прямо сообщай об этом."
)


def print_usage(result: LLMResult) -> None:
    """Печатает статистику использования токенов из ответа API."""

    if result.total_tokens is None:
        print("Провайдер не вернул статистику токенов")
        return

    print(f"Входные токены: {result.prompt_tokens}")
    print(f"Выходные токены: {result.completion_tokens}")
    print(f"Всего токенов: {result.total_tokens}")


def build_messages(user_text: str) -> list[ChatCompletionMessageParam]:
    """Собирает system- и user-сообщения для запроса к LLM."""

    return [
        {
            "role": "system",
            "content": SYSTEM_INSTRUCTION,
        },
        {
            "role": "user",
            "content": f"Обращение:\n{user_text}",
        },
    ]


def validate_summary(summary: str | None) -> str:
    """Возвращает очищенное резюме или бросает ValueError при некорректном ответе."""

    if summary is None:
        raise ValueError("Модель не вернула текст")

    cleaned = summary.strip()
    if not cleaned:
        raise ValueError("Модель вернула пустой ответ")
    if len(cleaned) > 300:
        raise ValueError("Резюме получилось слишком длинным")

    return cleaned


def summarize_request(client: LLMClient, user_text: str, settings: Settings) -> None:
    """Кратко пересказывает обращение и печатает метрики запроса."""

    text = user_text.strip()
    if not text:
        print("Ошибка: обращение не должно быть пустым.")
        return

    started_at = perf_counter()

    try:
        result = client.generate(build_messages(text))

    except openai.AuthenticationError:
        print("Ошибка авторизации: проверьте LLM_API_KEY.")
        return
    except openai.PermissionDeniedError:
        print("Нет доступа к модели: проверьте разрешения API-ключа.")
        return
    except openai.RateLimitError:
        print("Достигнут лимит запросов провайдера. Повторите запрос позднее.")
        return
    except openai.APITimeoutError:
        print("ProxyAPI не успел ответить за отведенное время.")
        return
    except openai.APIConnectionError:
        print("Не удалось соединиться с ProxyAPI. Проверьте сеть.")
        return
    except openai.APIStatusError as e:
        if e.status_code == 402:
            print("Недостаточно средств на балансе ProxyAPI.")
        else:
            print(f"API вернул ошибку со статусом {e.status_code}")
        if e.request_id:
            print(f"Request ID: {e.request_id}")
        return

    elapsed_seconds = perf_counter() - started_at

    if result.finish_reason == "length":
        print(
            "Ответ модели остановлен из-за ограничения длины: "
            f"{settings.max_output_tokens} токенов."
        )
        return
    if result.finish_reason != "stop":
        print(
            "Модель не вернула готовое резюме. "
            f"Причина завершения: {result.finish_reason}."
        )
        return

    try:
        answer = validate_summary(result.text)
    except ValueError as error:
        print(f"Некорректный ответ модели: {error}")
        return

    print("\nРезультат:")
    print(answer)

    print("\nМетрики:")
    print(f"Модель: {result.model}")
    print(f"Завершение: {result.finish_reason}")
    print(f"Время: {elapsed_seconds:.2f} с")

    print_usage(result)

    print(f"ID ответа: {result.response_id}")


def main() -> None:
    try:
        settings = Settings()  # type: ignore
    except ValidationError as error:
        print("Ошибка конфигурации:")
        for issue in error.errors():
            field = ".".join(str(part) for part in issue["loc"])
            print(f"- {field}: {issue['msg']}")
        return

    client = LLMClient(settings)

    print(f"Окружение: {settings.app_env}")
    print(f"Модель: {settings.model}")

    user_text = input("Введите текст обращения: ")
    summarize_request(client, user_text, settings)


if __name__ == "__main__":
    main()
