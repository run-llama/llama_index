from llama_index.llms.deepseek.utils import (
    FUNCTION_CALLING_MODELS,
    get_context_window,
)


def test_current_deepseek_models_support_function_calling_and_1m_context() -> None:
    for model in ("deepseek-flash", "deepseek-v4-pro"):
        assert model in FUNCTION_CALLING_MODELS
        assert get_context_window(model) == 1_000_000
