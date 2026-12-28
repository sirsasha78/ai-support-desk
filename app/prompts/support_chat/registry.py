from app.prompts.support_chat.v1_0_0 import SUPPORT_CHAT_PROMPT_V1_0_0
from app.prompts.support_chat.v1_1_0 import SUPPORT_CHAT_PROMPT_V1_1_0
from app.prompts.template import PromptTemplate, PromptTemplateError

ACTIVE_SUPPORT_CHAT_VERSION = "1.1.0"

_SUPPORT_CHAT_PROMPTS: dict[str, PromptTemplate] = {
    SUPPORT_CHAT_PROMPT_V1_0_0.version: SUPPORT_CHAT_PROMPT_V1_0_0,
    SUPPORT_CHAT_PROMPT_V1_1_0.version: SUPPORT_CHAT_PROMPT_V1_1_0,
}


def get_support_chat_prompt(version: str | None = None) -> PromptTemplate:
    """Возвращает шаблон промпта support_chat для указанной версии."""

    selected_version = (
        ACTIVE_SUPPORT_CHAT_VERSION if version is None else version.strip()
    )

    try:
        return _SUPPORT_CHAT_PROMPTS[selected_version]
    except KeyError as error:
        available = ", ".join(_SUPPORT_CHAT_PROMPTS)
        raise PromptTemplateError(
            f"Неизвестная версия support_chat: {selected_version}. Доступны: {available}"
        ) from error


def list_support_chat_versions() -> tuple[str, ...]:
    """Возвращает кортеж доступных версий промпта support_chat."""

    return tuple(_SUPPORT_CHAT_PROMPTS)
