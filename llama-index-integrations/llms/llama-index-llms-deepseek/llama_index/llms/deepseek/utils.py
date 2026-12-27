DEEPSEEK_MODEL_TO_CONTEXT_WINDOW = {
    "deepseek-chat": 64000,
    "deepseek-reasoner": 64000,
    # https://api-docs.deepseek.com/quick_start/pricing
    "deepseek-flash": 1048576,
    "deepseek-v4-pro": 1048576,
}

FUNCTION_CALLING_MODELS = {"deepseek-chat", "deepseek-flash", "deepseek-v4-pro"}


def _is_v4_model(model: str) -> bool:
    # Covers dated or point-release V4 names such as `deepseek-v4-flash`.
    return model.startswith("deepseek-v4")


def get_context_window(model: str) -> int:
    if model in DEEPSEEK_MODEL_TO_CONTEXT_WINDOW:
        return DEEPSEEK_MODEL_TO_CONTEXT_WINDOW[model]
    return 1048576 if _is_v4_model(model) else 64000


def is_function_calling_model(model: str) -> bool:
    return model in FUNCTION_CALLING_MODELS or _is_v4_model(model)
