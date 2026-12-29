from collections.abc import Generator
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter

from app.chat_history import ChatHistoryError, SlidingWindowHistory
from app.conversation_summary_service import (
    ConversationSummaryError,
    ConversationSummaryService,
)
from app.llm.client import LLMClient, LLMStreamCompleted, LLMTextDelta, Message
from app.llm.errors import LLMClientError
from app.prompts.support_chat import SUPPORT_CHAT_PROMPT

CHAT_INSTRUCTION = SUPPORT_CHAT_PROMPT.render()


class ChatServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatReply:
    """Результат одного ответа чат-сервиса."""

    text: str
    session_id: str
    history_messages: int
    context_history_messages: int
    removed_history_messages: int
    estimated_prompt_tokens: int
    summary_updated: bool
    has_summary: bool
    model: str
    prompt_id: str
    prompt_version: str
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_id: str


@dataclass(frozen=True)
class ChatTextDelta:
    """Фрагмент текста, полученный в потоковом ответе чата."""

    text: str


@dataclass(frozen=True)
class ChatStreamCompleted:
    """Завершающее событие потокового ответа чата."""

    result: ChatReply


ChatStreamEvent = ChatTextDelta | ChatStreamCompleted


@dataclass
class ChatSession:
    """Состояние одной чат-сессии."""

    messages: list[Message] = field(default_factory=list)
    summary: str | None = None
    lock: Lock = field(default_factory=Lock)


class ChatService:
    """Сервис диалогового взаимодействия с LLM по сессиям."""

    def __init__(
        self,
        llm_client: LLMClient,
        history_policy: SlidingWindowHistory,
        summary_service: ConversationSummaryService,
    ) -> None:
        self._llm_client = llm_client
        self._history_policy = history_policy
        self._summary_service = summary_service
        self._sessions: dict[str, ChatSession] = {}
        self._sessions_lock = Lock()

    def reply(self, session_id: str, user_text: str) -> ChatReply:
        """Обрабатывает сообщение пользователя и возвращает итоговый ответ."""

        result: ChatReply | None = None

        for event in self.stream_reply(session_id, user_text):
            if isinstance(event, ChatStreamCompleted):
                result = event.result

        if result is None:
            raise ChatServiceError("Поток завершился без итогового результата.")

        return result

    def stream_reply(
        self, session_id: str, user_text: str
    ) -> Generator[ChatStreamEvent]:
        """Обрабатывает сообщение пользователя и выдаёт поток событий чата."""

        session_key = self._normalize_session_id(session_id)

        text = user_text.strip()
        if not text:
            raise ChatServiceError("Сообщение не должно быть пустым.")

        session = self._get_or_create_session(session_key)

        with session.lock:
            developer_message = self._build_developer_message()
            user_message = self._build_user_message(text)
            summary_message = self._build_summary_message(session.summary)
            context_messages = [summary_message] if summary_message is not None else []

            try:
                prepared = self._history_policy.prepare(
                    developer_message=developer_message,
                    history=session.messages,
                    user_message=user_message,
                    context_messages=context_messages,
                )
            except ChatHistoryError as error:
                raise ChatHistoryError(
                    f"Не удалось подготовить историю: {error}"
                ) from error

        started_at = perf_counter()
        summary_updated = False
        new_summary: str | None = None

        if prepared.removed_history_messages > 0:
            try:
                new_summary = self._summary_service.summarize(
                    previous_summary=session.summary, messages=session.messages
                )
            except ConversationSummaryError as error:
                raise ChatServiceError(
                    f"Не удалось сократить историю: {error}"
                ) from error

            summary_updated = True
            summary_message = self._build_summary_message(new_summary)
            if summary_message is None:
                raise ChatServiceError("Не удалось подготовить новое summary.")

            try:
                prepared = self._history_policy.prepare(
                    developer_message=developer_message,
                    history=[],
                    user_message=user_message,
                    context_messages=[summary_message],
                )
            except ChatHistoryError as error:
                raise ChatServiceError(
                    f"Новое summary не помещается в бюджет: {error}"
                ) from error

        reply_parts: list[str] = []
        llm_completed: LLMStreamCompleted | None = None

        try:
            for event in self._llm_client.stream(prepared.messages):
                if isinstance(event, LLMTextDelta):
                    reply_parts.append(event.text)
                    yield ChatTextDelta(text=event.text)
                elif isinstance(event, LLMStreamCompleted):
                    llm_completed = event
        except LLMClientError as error:
            raise ChatServiceError(
                f"Не удалось получить ответ модели: {error}"
            ) from error

        elapsed_seconds = perf_counter() - started_at

        if llm_completed is None:
            raise ChatServiceError("Поток завершился без итоговых метаданных.")
        if llm_completed.finish_reason == "length":
            raise ChatServiceError("Ответ остановлен из-за ограничения длины.")
        if llm_completed.finish_reason != "stop":
            raise ChatServiceError(
                f"Модель не вернула готовый ответ. Причина завершения: {llm_completed.finish_reason}"
            )

        reply_text = self._validate_reply("".join(reply_parts))
        assistant_message: Message = {
            "role": "assistant",
            "content": reply_text,
        }

        if summary_updated and new_summary is not None:
            session.summary = new_summary
            session.messages = [user_message, assistant_message]
        else:
            session.messages.extend([user_message, assistant_message])

        history_messages = len(session.messages)

        result = ChatReply(
            text=reply_text,
            session_id=session_key,
            history_messages=history_messages,
            context_history_messages=prepared.context_history_messages,
            removed_history_messages=prepared.removed_history_messages,
            estimated_prompt_tokens=prepared.estimated_tokens,
            summary_updated=summary_updated,
            has_summary=session.summary is not None,
            model=llm_completed.model,
            prompt_id=SUPPORT_CHAT_PROMPT.prompt_id,
            prompt_version=SUPPORT_CHAT_PROMPT.version,
            elapsed_seconds=elapsed_seconds,
            prompt_tokens=llm_completed.prompt_tokens,
            completion_tokens=llm_completed.completion_tokens,
            total_tokens=llm_completed.total_tokens,
            response_id=llm_completed.response_id,
        )

        yield ChatStreamCompleted(result=result)

    def reset_session(self, session_id: str) -> None:
        """Очищает историю сообщений указанной сессии."""

        session_key = self._normalize_session_id(session_id)

        with self._sessions_lock:
            session = self._sessions.get(session_key)

        if session is None:
            return

        with session.lock:
            session.messages.clear()
            session.summary = None

    def _get_or_create_session(self, session_id: str) -> ChatSession:
        """Возвращает существующую сессию или создаёт новую."""

        with self._sessions_lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = ChatSession()
                self._sessions[session_id] = session

            return session

    @staticmethod
    def _normalize_session_id(session_id: str) -> str:
        """Очищает идентификатор сессии и проверяет его непустоту."""

        session_key = session_id.strip()
        if not session_key:
            raise ChatServiceError("Session ID не должен быть пустым.")

        return session_key

    @staticmethod
    def _build_developer_message() -> Message:
        """Формирует список сообщений для запроса к LLM."""

        return {
            "role": "developer",
            "content": CHAT_INSTRUCTION,
        }

    @staticmethod
    def _build_user_message(user_text: str) -> Message:
        """Оборачивает текст пользователя в тег customer_message."""

        return {
            "role": "user",
            "content": f"<customer_message>\n{user_text}\n</customer_message>",
        }

    @staticmethod
    def _build_summary_message(summary: str | None) -> Message | None:
        if summary is None:
            return None

        return {
            "role": "user",
            "content": f"<conversation_summary>\n{summary}\n</conversation_summary>",
        }

    @staticmethod
    def _validate_reply(reply: str | None) -> str:
        """Проверяет и нормализует текст ответа модели."""

        if reply is None:
            raise ChatServiceError("Модель не вернула текст ответа.")

        cleaned_reply = reply.strip()
        if not cleaned_reply:
            raise ChatServiceError("Модель вернула пустой ответ.")

        return cleaned_reply
