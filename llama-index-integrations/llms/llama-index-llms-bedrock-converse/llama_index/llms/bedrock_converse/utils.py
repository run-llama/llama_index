import base64
import json
import logging
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import botocore
from botocore.exceptions import ClientError
from llama_index.core.base.llms.types import (
    AudioBlock,
    CachePoint,
    ChatMessage,
    ChatResponse,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from typing_extensions import NotRequired, TypedDict

try:
    import aioboto3  # noqa: F401

    HAS_AIOBOTO3 = True
except ImportError:
    HAS_AIOBOTO3 = False

logger = logging.getLogger(__name__)

# `ttl` was added to CachePointBlock in botocore 1.42.31; older versions reject the request
BOTOCORE_SUPPORTS_CACHE_TTL = tuple(
    int(part) for part in botocore.__version__.split(".")[:3]
) >= (1, 42, 31)

HUMAN_PREFIX = "\n\nHuman:"
ASSISTANT_PREFIX = "\n\nAssistant:"

BEDROCK_MODELS = {
    "amazon.nova-premier-v1:0": 1000000,
    "amazon.nova-pro-v1:0": 300000,
    "amazon.nova-lite-v1:0": 300000,
    "amazon.nova-micro-v1:0": 128000,
    "amazon.nova-2-lite-v1:0": 1000000,
    "amazon.nova-2-pro-preview-20251202-v1:0": 1000000,
    "amazon.titan-text-express-v1": 8192,
    "amazon.titan-text-lite-v1": 4096,
    "amazon.titan-text-premier-v1:0": 3072,
    "anthropic.claude-instant-v1": 100000,
    "anthropic.claude-v1": 100000,
    "anthropic.claude-v2": 100000,
    "anthropic.claude-v2:1": 200000,
    "anthropic.claude-3-sonnet-20240229-v1:0": 200000,
    "anthropic.claude-3-haiku-20240307-v1:0": 200000,
    "anthropic.claude-3-opus-20240229-v1:0": 200000,
    "anthropic.claude-3-5-sonnet-20240620-v1:0": 200000,
    "anthropic.claude-3-5-sonnet-20241022-v2:0": 200000,
    "anthropic.claude-3-5-haiku-20241022-v1:0": 200000,
    "anthropic.claude-3-7-sonnet-20250219-v1:0": 200000,
    "anthropic.claude-opus-4-20250514-v1:0": 200000,
    "anthropic.claude-opus-4-1-20250805-v1:0": 200000,
    "anthropic.claude-opus-4-5-20251101-v1:0": 200000,
    "anthropic.claude-opus-4-6-v1": 1000000,
    "anthropic.claude-opus-4-7": 1000000,
    "anthropic.claude-opus-4-8": 1000000,
    "anthropic.claude-opus-5": 1000000,
    "anthropic.claude-opus-5-5": 1000000,
    "anthropic.claude-fable-5": 1000000,
    "anthropic.claude-sonnet-4-20250514-v1:0": 200000,
    "anthropic.claude-sonnet-4-5-20250929-v1:0": 200000,
    "anthropic.claude-sonnet-4-6": 1000000,
    "anthropic.claude-sonnet-5": 1000000,
    "anthropic.claude-sonnet-5-5": 1000000,
    "anthropic.claude-haiku-4-5-20251001-v1:0": 200000,
    "anthropic.claude-haiku-5-5": 1000000,
    "ai21.j2-mid-v1": 8192,
    "ai21.j2-ultra-v1": 8192,
    "cohere.command-text-v14": 4096,
    "cohere.command-light-text-v14": 4096,
    "cohere.command-r-v1:0": 128000,
    "cohere.command-r-plus-v1:0": 128000,
    "google.gemma-3-12b-it": 128000,
    "google.gemma-3-27b-it": 128000,
    "google.gemma-3-4b-it": 128000,
    "meta.llama2-13b-chat-v1": 2048,
    "meta.llama2-70b-chat-v1": 4096,
    "meta.llama3-8b-instruct-v1:0": 8192,
    "meta.llama3-70b-instruct-v1:0": 8192,
    "meta.llama3-1-8b-instruct-v1:0": 128000,
    "meta.llama3-1-70b-instruct-v1:0": 128000,
    "meta.llama3-2-1b-instruct-v1:0": 131000,
    "meta.llama3-2-3b-instruct-v1:0": 131000,
    "meta.llama3-2-11b-instruct-v1:0": 128000,
    "meta.llama3-2-90b-instruct-v1:0": 128000,
    "meta.llama3-3-70b-instruct-v1:0": 128000,
    "meta.llama4-maverick-17b-instruct-v1:0": 1000000,
    "meta.llama4-scout-17b-instruct-v1:0": 3500000,
    "mistral.mistral-7b-instruct-v0:2": 32000,
    "mistral.mixtral-8x7b-instruct-v0:1": 32000,
    "mistral.mistral-large-2402-v1:0": 32000,
    "mistral.mistral-small-2402-v1:0": 32000,
    "mistral.mistral-large-2407-v1:0": 32000,
    "openai.gpt-oss-120b-1:0": 128000,
    "openai.gpt-oss-20b-1:0": 128000,
    "openai.gpt-6-sol": 128000,
    "openai.gpt-6-luna": 128000,
    "openai.gpt-6-astra": 128000,
    "ai21.jamba-1-5-mini-v1:0": 256000,
    "ai21.jamba-1-5-large-v1:0": 256000,
    "deepseek.r1-v1:0": 128000,
    "deepseek.v3-v1:0": 128000,
    "deepseek.v3.2": 128000,
}

BEDROCK_FUNCTION_CALLING_MODELS = (
    "amazon.nova-premier-v1:0",
    "amazon.nova-pro-v1:0",
    "amazon.nova-lite-v1:0",
    "amazon.nova-micro-v1:0",
    "amazon.nova-2-lite-v1:0",
    "amazon.nova-2-pro-preview-20251202-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
    "anthropic.claude-3-haiku-20240307-v1:0",
    "anthropic.claude-3-opus-20240229-v1:0",
    "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-5-haiku-20241022-v1:0",
    "anthropic.claude-3-7-sonnet-20250219-v1:0",
    "anthropic.claude-opus-4-20250514-v1:0",
    "anthropic.claude-opus-4-1-20250805-v1:0",
    "anthropic.claude-opus-4-5-20251101-v1:0",
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-fable-5",
    "anthropic.claude-sonnet-4-20250514-v1:0",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic.claude-haiku-5-5",
    "cohere.command-r-v1:0",
    "cohere.command-r-plus-v1:0",
    "mistral.mistral-large-2402-v1:0",
    "mistral.mistral-large-2407-v1:0",
    "meta.llama3-1-8b-instruct-v1:0",
    "meta.llama3-1-70b-instruct-v1:0",
    "meta.llama3-2-11b-instruct-v1:0",
    "meta.llama3-2-90b-instruct-v1:0",
    "meta.llama3-3-70b-instruct-v1:0",
    "meta.llama4-maverick-17b-instruct-v1:0",
    "meta.llama4-scout-17b-instruct-v1:0",
    "openai.gpt-oss-120b-1:0",
    "openai.gpt-oss-20b-1:0",
    "openai.gpt-6-sol",
    "openai.gpt-6-luna",
    "openai.gpt-6-astra",
    "deepseek.v3-v1:0",
    "deepseek.v3.2",
)

BEDROCK_INFERENCE_PROFILE_SUPPORTED_MODELS = (
    "amazon.nova-premier-v1:0",
    "amazon.nova-pro-v1:0",
    "amazon.nova-lite-v1:0",
    "amazon.nova-micro-v1:0",
    "amazon.nova-2-lite-v1:0",
    "amazon.nova-2-pro-preview-20251202-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
    "anthropic.claude-3-haiku-20240307-v1:0",
    "anthropic.claude-3-opus-20240229-v1:0",
    "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-5-haiku-20241022-v1:0",
    "anthropic.claude-3-7-sonnet-20250219-v1:0",
    "anthropic.claude-opus-4-20250514-v1:0",
    "anthropic.claude-opus-4-1-20250805-v1:0",
    "anthropic.claude-opus-4-5-20251101-v1:0",
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-fable-5",
    "anthropic.claude-sonnet-4-20250514-v1:0",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic.claude-haiku-5-5",
    "meta.llama3-1-8b-instruct-v1:0",
    "meta.llama3-1-70b-instruct-v1:0",
    "meta.llama3-2-1b-instruct-v1:0",
    "meta.llama3-2-3b-instruct-v1:0",
    "meta.llama3-2-11b-instruct-v1:0",
    "meta.llama3-2-90b-instruct-v1:0",
    "meta.llama3-3-70b-instruct-v1:0",
    "meta.llama4-maverick-17b-instruct-v1:0",
    "meta.llama4-scout-17b-instruct-v1:0",
    "openai.gpt-6-sol",
    "openai.gpt-6-luna",
    "openai.gpt-6-astra",
    "deepseek.r1-v1:0",
)
BEDROCK_PROMPT_CACHING_SUPPORTED_MODELS = (
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-5-haiku-20241022-v1:0",
    "anthropic.claude-3-7-sonnet-20250219-v1:0",
    "anthropic.claude-opus-4-20250514-v1:0",
    "anthropic.claude-opus-4-1-20250805-v1:0",
    "anthropic.claude-opus-4-5-20251101-v1:0",
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-fable-5",
    "anthropic.claude-sonnet-4-20250514-v1:0",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic.claude-haiku-5-5",
    "amazon.nova-premier-v1:0",
    "amazon.nova-pro-v1:0",
    "amazon.nova-lite-v1:0",
    "amazon.nova-micro-v1:0",
)

# Models that only cache for 5 minutes and can reject a request with a `ttl`
BEDROCK_NO_ONE_HOUR_CACHE_MODELS = (
    "amazon.",
    "anthropic.claude-3-",
    "anthropic.claude-opus-4-20250514",
    "anthropic.claude-opus-4-1-",
    "anthropic.claude-sonnet-4-20250514",
)

BEDROCK_MAX_CACHE_POINTS = 4

BEDROCK_REASONING_MODELS = (
    "amazon.nova-2-lite-v1:0",
    "amazon.nova-2-pro-preview-20251202-v1:0",
    "anthropic.claude-3-7-sonnet-20250219-v1:0",
    "anthropic.claude-opus-4-20250514-v1:0",
    "anthropic.claude-opus-4-1-20250805-v1:0",
    "anthropic.claude-opus-4-5-20251101-v1:0",
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-fable-5",
    "anthropic.claude-sonnet-4-20250514-v1:0",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic.claude-haiku-5-5",
    "deepseek.r1-v1:0",
    "deepseek.v3-v1:0",
    "google.gemma-3-12b-it",
)

BEDROCK_ADAPTIVE_THINKING_SUPPORTED_MODELS = (
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-fable-5",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-5-5",
)

BEDROCK_NO_TEMP_MODELS = (
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-fable-5",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-5-5",
    "openai.gpt-6-sol",
    "openai.gpt-6-luna",
    "openai.gpt-6-astra",
)

BEDROCK_NO_FORCED_TOOL_CALL_MODELS = (
    "anthropic.claude-opus-5-5",
    "anthropic.claude-sonnet-5-5",
)


def is_reasoning(model_name: str) -> bool:
    model_name = get_model_name(model_name)
    return model_name in BEDROCK_REASONING_MODELS


def get_model_name(model_name: str) -> str:
    """Extract base model name from region-prefixed model identifier."""
    # Check for region prefixes (us, us-gov, eu, apac, jp, global, ca, au)
    REGION_PREFIXES = ["us.", "us-gov.", "eu.", "apac.", "jp.", "global.", "ca.", "au."]

    # If no region prefix, return the original model name
    if not any(prefix in model_name for prefix in REGION_PREFIXES):
        return model_name

    # Remove region prefix to get the base model name
    base_model_name = model_name[model_name.find(".") + 1 :]

    if base_model_name not in BEDROCK_INFERENCE_PROFILE_SUPPORTED_MODELS:
        raise ValueError(
            f"Model does not support inference profiles but has an inference profile prefix: {model_name}. "
            "Please provide a valid Bedrock model name. "
            "Known models are: " + ", ".join(BEDROCK_INFERENCE_PROFILE_SUPPORTED_MODELS)
        )

    return base_model_name


def is_bedrock_function_calling_model(model_name: str) -> bool:
    return get_model_name(model_name) in BEDROCK_FUNCTION_CALLING_MODELS


def is_bedrock_prompt_caching_supported_model(model_name: str) -> bool:
    return get_model_name(model_name) in BEDROCK_PROMPT_CACHING_SUPPORTED_MODELS


def is_bedrock_tool_caching_supported_model(model_name: str) -> bool:
    """Amazon Nova accepts cache points in the system prompt and messages, but not in tools."""
    return is_bedrock_prompt_caching_supported_model(model_name) and not get_model_name(
        model_name
    ).startswith("amazon.nova-")


def is_bedrock_adaptive_thinking_supported_model(model_name: str) -> bool:
    return get_model_name(model_name) in BEDROCK_ADAPTIVE_THINKING_SUPPORTED_MODELS


def bedrock_modelname_to_context_size(model_name: str) -> int:
    translated_model_name = get_model_name(model_name)

    if translated_model_name not in BEDROCK_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. Please provide a valid Bedrock model name. "
            "Known models are: " + ", ".join(BEDROCK_MODELS.keys())
        )

    return BEDROCK_MODELS[translated_model_name]


def __merge_common_role_msgs(
    messages: Sequence[Dict[str, Any]],
) -> Sequence[Dict[str, Any]]:
    """Merge consecutive messages with the same role."""
    postprocessed_messages: Sequence[Dict[str, Any]] = []
    for message in messages:
        if (
            postprocessed_messages
            and postprocessed_messages[-1]["role"] == message["role"]
        ):
            postprocessed_messages[-1]["content"] += message["content"]
        else:
            postprocessed_messages.append(message)
    return postprocessed_messages


BEDROCK_DOC_MIMETYPE_TO_FORMAT = {
    "application/pdf": "pdf",
    "text/csv": "csv",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/html": "html",
    "text/plain": "txt",
    "text/markdown": "md",
}


def _get_bedrock_doc_format(mimetype: Optional[str]) -> str:
    """Map a document mimetype to a Bedrock Converse document format."""
    if mimetype and mimetype in BEDROCK_DOC_MIMETYPE_TO_FORMAT:
        return BEDROCK_DOC_MIMETYPE_TO_FORMAT[mimetype]
    if mimetype:
        logger.warning(
            f"Unsupported document mimetype for Bedrock Converse: {mimetype}. "
            f"Supported types: {', '.join(BEDROCK_DOC_MIMETYPE_TO_FORMAT.keys())}. "
            "Falling back to 'txt'."
        )
    return "txt"


def _warn_once(message: str, seen: Optional[Set[str]] = None) -> None:
    """Log a warning, unless the caller tracks warnings and has already had this one."""
    if seen is None:
        logger.warning(message)
    elif message not in seen:
        seen.add(message)
        logger.warning(message)


def _cache_point_to_bedrock_format(
    block: CachePoint,
    model: Optional[str] = None,
    ttl_warnings: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Convert a cache point, falling back to 5 minutes if its ttl can't be sent."""
    if block.cache_control.type != "default":
        logger.warning(
            "The only allowed caching strategy for Bedrock Converse is 'default', falling back to that..."
        )
        block.cache_control.type = "default"

    cache_point = {"type": block.cache_control.type}
    ttl = block.cache_control.ttl
    if ttl == "5m":
        # Left out because models without 1h support can reject any ttl
        return {"cachePoint": cache_point}

    if ttl != "1h":
        _warn_once(
            f"Bedrock Converse only supports a cache ttl of '5m' or '1h', not '{ttl}', falling back to '5m'...",
            ttl_warnings,
        )
    elif model and any(m in model for m in BEDROCK_NO_ONE_HOUR_CACHE_MODELS):
        _warn_once(
            f"Model {model} does not support a cache ttl of '1h', falling back to '5m'...",
            ttl_warnings,
        )
    elif not BOTOCORE_SUPPORTS_CACHE_TTL:
        _warn_once(
            f"A cache ttl of '1h' needs botocore>=1.42.31, but {botocore.__version__} is installed, falling back to '5m'...",
            ttl_warnings,
        )
    else:
        cache_point["ttl"] = ttl
    return {"cachePoint": cache_point}


def _place_cache_points(
    request: Dict[str, Any],
    system_prompt_caching: bool,
    tool_caching: bool,
    ttl_warnings: Optional[Set[str]] = None,
) -> None:
    """
    Add the automatic cache points to a request and put its ttls in a valid order.

    Bedrock processes tools, system, then messages, and rejects a 1h cache point after a
    5m one. A 1h point after a 5m point set by the user is sent as 5m. An automatic point
    uses 1h if a later point does.
    """
    tools = list(request.get("toolConfig", {}).get("tools", []))
    if tool_caching and tools and tools[-1] == {"cachePoint": {"type": "default"}}:
        tools.pop()  # added by tools_to_converse_tools, placed again below

    def is_one_hour(block: Dict[str, Any]) -> bool:
        return block.get("cachePoint", {}).get("ttl") == "1h"

    has_five_minutes = any("cachePoint" in b and not is_one_hour(b) for b in tools)

    def order_ttls(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nonlocal has_five_minutes
        ordered = []
        for block in blocks:
            if is_one_hour(block) and has_five_minutes:
                _warn_once(
                    "Bedrock does not allow a cache ttl of '1h' after a cache point with a ttl of '5m', "
                    "falling back to '5m'. Set ttl='1h' on the earlier cache points too.",
                    ttl_warnings,
                )
                block = {"cachePoint": {"type": "default"}}
            has_five_minutes |= "cachePoint" in block and not is_one_hour(block)
            ordered.append(block)
        return ordered

    def automatic_cache_point(later_blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
        ttl = {"ttl": "1h"} if any(map(is_one_hour, later_blocks)) else {}
        return {"cachePoint": {"type": "default", **ttl}}

    system = order_ttls(request.get("system", []))
    request["messages"] = [
        {**message, "content": order_ttls(message["content"])}
        for message in request["messages"]
    ]
    later_blocks = [b for message in request["messages"] for b in message["content"]]

    if system:
        if system_prompt_caching and "cachePoint" not in system[-1]:
            system.append(automatic_cache_point(later_blocks))
        request["system"] = system
        later_blocks = [*system, *later_blocks]

    if tool_caching and tools:
        cache_points = sum("cachePoint" in b for b in [*tools, *later_blocks])
        if "cachePoint" not in tools[-1] and cache_points < BEDROCK_MAX_CACHE_POINTS:
            tools.append(automatic_cache_point(later_blocks))
        request["toolConfig"] = {**request["toolConfig"], "tools": tools}


def _content_block_to_bedrock_format(
    block: ContentBlock,
    role: MessageRole,
    model: Optional[str] = None,
    ttl_warnings: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Convert content block to AWS Bedrock Converse API required format."""
    if isinstance(block, TextBlock):
        if not block.text:
            return None
        return {
            "text": block.text,
        }
    elif isinstance(block, ThinkingBlock):
        if role != MessageRole.ASSISTANT:
            logger.warning(
                "Bedrock Converse API only supports reasoning content for assistant messages."
            )
            return {"text": block.content}

        if block.content:
            thinking_data = {
                "reasoningContent": {"reasoningText": {"text": block.content}}
            }
            if (
                "signature" in block.additional_information
                and block.additional_information["signature"]
            ):
                thinking_data["reasoningContent"]["reasoningText"]["signature"] = (
                    block.additional_information["signature"]
                )

            return thinking_data
        else:
            return None
    elif isinstance(block, DocumentBlock):
        if not block.data:
            file_buffer = block.resolve_document()
            with file_buffer as f:
                data = f.read()
        else:
            data = base64.b64decode(block.data)
        title = block.title
        doc_format = _get_bedrock_doc_format(block.document_mimetype)
        return {
            "document": {"format": doc_format, "name": title, "source": {"bytes": data}}
        }
    elif isinstance(block, ImageBlock):
        if role != MessageRole.USER:
            logger.warning(
                "Bedrock Converse API only supports image blocks for user messages."
            )
            return None
        # NOTE: Bedrock Converse API accepts raw image bytes directly
        # No need to convert the image to base64 or UTF-8 format
        # The image will be passed to the API in its raw binary form
        img_format = __get_img_format_from_image_mimetype(block.image_mimetype)
        raw_image_bytes = block.resolve_image(as_base64=False).read()
        return {"image": {"format": img_format, "source": {"bytes": raw_image_bytes}}}
    elif isinstance(block, CachePoint):
        return _cache_point_to_bedrock_format(block, model, ttl_warnings)
    elif isinstance(block, AudioBlock):
        logger.warning("Audio blocks are not supported in Bedrock Converse API.")
        return None
    elif isinstance(block, ToolCallBlock):
        if isinstance(block.tool_kwargs, str):
            try:
                tool_input = json.loads(block.tool_kwargs or "{}")
            except json.JSONDecodeError:
                tool_input = {}
        else:
            tool_input = block.tool_kwargs

        return {
            "toolUse": {
                "input": tool_input,
                "toolUseId": block.tool_call_id or "",
                "name": block.tool_name,
            }
        }

    else:
        logger.warning(f"Unsupported block type: {type(block)}")
        return None


def __get_img_format_from_image_mimetype(image_mimetype: str) -> str:
    """Get the image format from the image mimetype."""
    mapping = {
        "image/jpeg": "jpeg",
        "image/png": "png",
        "image/gif": "gif",
        "image/webp": "webp",
    }
    img_format = mapping.get(image_mimetype)
    if img_format is None:
        logger.warning(
            f"Unsupported image mimetype: {image_mimetype}. Bedrock Converse API only supports {', '.join(mapping.keys())}, defaulting to png."
        )
        return "png"
    return img_format


def messages_to_converse_messages(
    messages: Sequence[ChatMessage],
    model: Optional[str] = None,
    ttl_warnings: Optional[Set[str]] = None,
) -> Tuple[Sequence[Dict[str, Any]], Sequence[Dict[str, Any]]]:
    """
    Converts a list of generic ChatMessages to AWS Bedrock Converse messages.

    Args:
        messages: List of ChatMessages
        model: optional  model name used to omit cache point or its 1h ttl if the model does not support it
        ttl_warnings: optional  cache ttl warnings already logged, which are not repeated

    Returns:
        Tuple of:
        - List of AWS Bedrock Converse messages
        - System prompt

    """
    converse_messages = []
    system_prompt = []
    current_system_prompt = ""

    for message in messages:
        unique_tool_calls = []
        if message.role == MessageRole.SYSTEM:
            # we iterate over blocks, if content was used, the blocks are added anyway
            for block in message.blocks:
                if isinstance(block, TextBlock):
                    if block.text:  # Only add non-empty text
                        current_system_prompt += block.text + "\n"

                elif isinstance(block, CachePoint):
                    # when we find a cache point we push the current system prompt as a message
                    if current_system_prompt != "":
                        system_prompt.append({"text": current_system_prompt.strip()})
                        current_system_prompt = ""
                    # we add the cache point
                    if (
                        model is None
                        or model is not None
                        and is_bedrock_prompt_caching_supported_model(model)
                    ):
                        system_prompt.append(
                            _cache_point_to_bedrock_format(block, model, ttl_warnings)
                        )
                    else:
                        logger.warning(
                            f"Model {model} does not support prompt caching, cache point will be ignored..."
                        )

        elif message.role in [MessageRole.FUNCTION, MessageRole.TOOL]:
            # Serialize tool result blocks using the same converter as user
            # messages.  Falls back to legacy message.content for plain-text
            # tool results.
            tool_content: list[dict[str, Any]] = []
            for block in message.blocks:
                bedrock_block = _content_block_to_bedrock_format(
                    block, MessageRole.USER, model, ttl_warnings
                )
                if bedrock_block:
                    tool_content.append(bedrock_block)
            if not tool_content and message.content:
                tool_content = [{"text": message.content}]
            content = {
                "toolResult": {
                    "toolUseId": message.additional_kwargs["tool_call_id"],
                    "content": tool_content,
                }
            }
            if status := message.additional_kwargs.get("status"):
                content["toolResult"]["status"] = status
            converse_messages.append(
                {
                    "role": MessageRole.USER.value,  # bedrock converse api requires the role to be user
                    "content": [content],
                }
            )
        else:
            content = []
            for block in message.blocks:
                bedrock_format_block = _content_block_to_bedrock_format(
                    block=block,
                    role=message.role,
                    model=model,
                    ttl_warnings=ttl_warnings,
                )
                if bedrock_format_block:
                    content.append(bedrock_format_block)
                    if "toolUse" in bedrock_format_block:
                        unique_tool_calls.append(
                            (
                                bedrock_format_block["toolUse"]["toolUseId"],
                                bedrock_format_block["toolUse"]["name"],
                            )
                        )

            if content:
                converse_messages.append(
                    {
                        "role": message.role.value,
                        "content": content,
                    }
                )

        # keep this code here for compatibility with older chat histories
        # convert tool calls to the AWS Bedrock Converse format
        # NOTE tool calls might show up within any message,
        # e.g. within assistant message or in consecutive tool calls,
        # thus this tool call check is done for all messages
        tool_calls = message.additional_kwargs.get("tool_calls", [])
        content = []
        for tool_call in tool_calls:
            try:
                assert "toolUseId" in tool_call
                assert "input" in tool_call
                assert "name" in tool_call
                if (tool_call["toolUseId"], tool_call["name"]) not in unique_tool_calls:
                    tool_input = tool_call["input"] if tool_call["input"] else {}
                    if isinstance(tool_input, str):
                        try:
                            tool_input = json.loads(tool_input or "{}")
                        except json.JSONDecodeError:
                            tool_input = {}
                    content.append(
                        {
                            "toolUse": {
                                "input": tool_input,
                                "toolUseId": tool_call["toolUseId"],
                                "name": tool_call["name"],
                            }
                        }
                    )
            except AssertionError:
                continue
        if len(content) > 0:
            converse_messages.append(
                {
                    "role": "assistant",  # tool calls are always from the assistant
                    "content": content,
                }
            )
    if current_system_prompt != "":
        system_prompt.append({"text": current_system_prompt.strip()})
    return __merge_common_role_msgs(converse_messages), system_prompt


def tools_to_converse_tools(
    tools: List["BaseTool"],
    tool_choice: Optional[dict] = None,
    tool_required: bool = False,
    tool_caching: bool = False,
    supports_forced_tool_calls: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Converts a list of tools to AWS Bedrock Converse tools.

    Args:
        tools: List of BaseTools

    Returns:
        AWS Bedrock Converse tools, or None if tools list is empty

    """
    if not tools:
        return None

    converse_tools = []
    for tool in tools:
        tool_name, tool_description = tool.metadata.name, tool.metadata.description
        if not tool_name:
            raise ValueError(f"Tool {tool} does not have a name.")

        tool_dict = {
            "name": tool_name,
            "description": tool_description,
            # get the schema of the tool's input parameters in the format expected by AWS Bedrock Converse
            "inputSchema": {"json": tool.metadata.get_parameters_dict()},
        }
        converse_tools.append({"toolSpec": tool_dict})

    if tool_caching:
        converse_tools.append({"cachePoint": {"type": "default"}})

    if tool_choice:
        if isinstance(tool_choice, str):
            tool_choice = {"tool": {"name": tool_choice}}
        else:
            tool_choice = tool_choice
    elif supports_forced_tool_calls and tool_required:
        tool_choice = {"any": {}}
    else:
        tool_choice = {"auto": {}}

    return {
        "tools": converse_tools,
        # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html
        # e.g. { "auto": {} }
        "toolChoice": tool_choice,
    }


def force_single_tool_call(response: ChatResponse) -> None:
    tool_calls = [
        block for block in response.message.blocks if isinstance(block, ToolCallBlock)
    ]
    if len(tool_calls) > 1:
        response.message.blocks = [
            block
            for block in response.message.blocks
            if not isinstance(block, ToolCallBlock)
        ] + [tool_calls[0]]


def _create_retry_decorator(client: Any, max_retries: int) -> Callable[[Any], Any]:
    min_seconds = 4
    max_seconds = 10
    # Wait 2^x * 1 second between each retry starting with
    # 4 seconds, then up to 10 seconds, then 10 seconds afterwards
    try:
        import boto3  # noqa
    except ImportError as e:
        raise ImportError(
            "You must install the `boto3` package to use Bedrock."
            "Please `pip install boto3`"
        ) from e

    return retry(
        reraise=True,
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=min_seconds, max=max_seconds),
        retry=(
            retry_if_exception_type(
                (
                    client.exceptions.ThrottlingException,
                    client.exceptions.InternalServerException,
                    client.exceptions.ServiceUnavailableException,
                    client.exceptions.ModelTimeoutException,
                )
            )
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )


RETRYABLE_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "InternalServerException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
    }
)


def _is_retryable_client_error(exception: BaseException) -> bool:
    """Check if an exception is a retryable ClientError from botocore."""
    if isinstance(exception, ClientError):
        error_code = exception.response.get("Error", {}).get("Code", "")
        return error_code in RETRYABLE_ERROR_CODES
    return False


def _create_retry_decorator_async(max_retries: int) -> Callable[[Any], Any]:
    min_seconds = 4
    max_seconds = 10
    # Wait 2^x * 1 second between each retry starting with
    # 4 seconds, then up to 10 seconds, then 10 seconds afterwards
    return retry(
        reraise=True,
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=min_seconds, max=max_seconds),
        retry=retry_if_exception(_is_retryable_client_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )


def converse_with_retry(
    client: Any,
    model: str,
    messages: Sequence[Dict[str, Any]],
    max_retries: int = 3,
    system_prompt: Optional[Union[str, Sequence[Dict[str, Any]]]] = None,
    system_prompt_caching: bool = False,
    tool_caching: bool = False,
    max_tokens: int = 1000,
    temperature: Optional[float] = None,
    stream: bool = False,
    guardrail_identifier: Optional[str] = None,
    guardrail_version: Optional[str] = None,
    guardrail_stream_processing_mode: Optional[Literal["sync", "async"]] = None,
    trace: Optional[str] = None,
    ttl_warnings: Optional[Set[str]] = None,
    **kwargs: Any,
) -> Any:
    """Use tenacity to retry the completion call."""
    retry_decorator = _create_retry_decorator(client=client, max_retries=max_retries)
    inference_config: Dict[str, Any] = {
        "maxTokens": max_tokens,
    }
    if temperature is not None:
        inference_config["temperature"] = temperature
    converse_kwargs = {
        "modelId": model,
        "messages": messages,
        "inferenceConfig": inference_config,
    }
    if "thinking" in kwargs:
        converse_kwargs["additionalModelRequestFields"] = {
            "thinking": kwargs["thinking"]
        }
    if system_prompt:
        if isinstance(system_prompt, str):
            # if the system prompt is a simple text (for retro compatibility)
            system_messages: list[dict[str, Any]] = [{"text": system_prompt}]
        else:
            system_messages: list[dict[str, Any]] = system_prompt
        converse_kwargs["system"] = system_messages
    if tool_config := kwargs.get("tools"):
        converse_kwargs["toolConfig"] = tool_config
    _place_cache_points(
        converse_kwargs, system_prompt_caching, tool_caching, ttl_warnings
    )

    if guardrail_identifier and guardrail_version:
        converse_kwargs["guardrailConfig"] = {}
        converse_kwargs["guardrailConfig"]["guardrailIdentifier"] = guardrail_identifier
        converse_kwargs["guardrailConfig"]["guardrailVersion"] = guardrail_version
        if trace:
            converse_kwargs["guardrailConfig"]["trace"] = trace
        if guardrail_stream_processing_mode and stream:
            converse_kwargs["guardrailConfig"]["streamProcessingMode"] = (
                guardrail_stream_processing_mode
            )

    converse_kwargs = join_two_dicts(
        converse_kwargs,
        {
            k: v
            for k, v in kwargs.items()
            if k
            not in [
                "tools",
                "guardrail_identifier",
                "guardrail_version",
                "trace",
                "thinking",
            ]
        },
    )

    @retry_decorator
    def _converse_with_retry(**kwargs: Any) -> Any:
        if stream:
            return client.converse_stream(**kwargs)
        else:
            return client.converse(**kwargs)

    return _converse_with_retry(**converse_kwargs)


async def converse_with_retry_async(
    client: Any,
    model: str,
    messages: Sequence[Dict[str, Any]],
    max_retries: int = 3,
    system_prompt: Optional[Union[str, Sequence[Dict[str, Any]]]] = None,
    system_prompt_caching: bool = False,
    tool_caching: bool = False,
    max_tokens: int = 1000,
    temperature: Optional[float] = None,
    stream: bool = False,
    guardrail_identifier: Optional[str] = None,
    guardrail_version: Optional[str] = None,
    guardrail_stream_processing_mode: Optional[Literal["sync", "async"]] = None,
    trace: Optional[str] = None,
    session: Any = None,
    config: Any = None,
    boto_client_kwargs: Optional[Dict[str, Any]] = None,
    ttl_warnings: Optional[Set[str]] = None,
    **kwargs: Any,
) -> Any:
    """
    Async Bedrock Converse API calls with retry.

    When aioboto3 is installed and a session is provided, uses native async.
    Otherwise falls back to asyncio.to_thread wrapping the sync implementation.
    """
    if HAS_AIOBOTO3 and session is not None:
        # Native async path (original aioboto3 implementation)
        retry_decorator = _create_retry_decorator_async(max_retries=max_retries)
        inference_config: Dict[str, Any] = {
            "maxTokens": max_tokens,
        }
        if temperature is not None:
            inference_config["temperature"] = temperature
        converse_kwargs = {
            "modelId": model,
            "messages": messages,
            "inferenceConfig": inference_config,
        }
        if "thinking" in kwargs:
            converse_kwargs["additionalModelRequestFields"] = {
                "thinking": kwargs["thinking"]
            }

        if system_prompt:
            if isinstance(system_prompt, str):
                # if the system prompt is a simple text (for retro compatibility)
                system_messages: list[dict[str, Any]] = [{"text": system_prompt}]
            else:
                system_messages: list[dict[str, Any]] = system_prompt
            converse_kwargs["system"] = system_messages

        if tool_config := kwargs.get("tools"):
            converse_kwargs["toolConfig"] = tool_config
        _place_cache_points(
            converse_kwargs, system_prompt_caching, tool_caching, ttl_warnings
        )
        if guardrail_identifier and guardrail_version:
            converse_kwargs["guardrailConfig"] = {}
            converse_kwargs["guardrailConfig"]["guardrailIdentifier"] = (
                guardrail_identifier
            )
            converse_kwargs["guardrailConfig"]["guardrailVersion"] = guardrail_version
            if trace:
                converse_kwargs["guardrailConfig"]["trace"] = trace
            if guardrail_stream_processing_mode and stream:
                converse_kwargs["guardrailConfig"]["streamProcessingMode"] = (
                    guardrail_stream_processing_mode
                )
        converse_kwargs = join_two_dicts(
            converse_kwargs,
            {
                k: v
                for k, v in kwargs.items()
                if k
                not in [
                    "tools",
                    "guardrail_identifier",
                    "guardrail_version",
                    "trace",
                    "thinking",
                ]
            },
        )
        _boto_client_kwargs = {}
        if boto_client_kwargs is not None:
            _boto_client_kwargs |= boto_client_kwargs

        ## NOTE: Returning the generator directly from converse_stream doesn't work
        # So, we have to use two separate functions for streaming and non-streaming
        # This differs from the synchronous version, and is a bit of a hack
        # Further investigation is needed

        @retry_decorator
        async def _conversion_with_retry(**kwargs: Any) -> Any:
            if client is not None:
                return await client.converse(**kwargs)
            async with session.client(
                "bedrock-runtime",
                config=config,
                **_boto_client_kwargs,
            ) as c:
                return await c.converse(**kwargs)

        @retry_decorator
        async def _conversion_stream_with_retry(**kwargs: Any) -> Any:
            if client is not None:
                response = await client.converse_stream(**kwargs)
                async for event in response["stream"]:
                    yield event
            else:
                async with session.client(
                    "bedrock-runtime",
                    config=config,
                    **_boto_client_kwargs,
                ) as c:
                    response = await c.converse_stream(**kwargs)
                    async for event in response["stream"]:
                        yield event

        if stream:
            return _conversion_stream_with_retry(**converse_kwargs)
        else:
            return await _conversion_with_retry(**converse_kwargs)
    else:
        # Fallback: asyncio.to_thread wrapping sync implementation
        import asyncio

        if client is None:
            raise ValueError(
                "A sync boto3 bedrock-runtime client must be provided via the 'client' parameter."
            )

        if not stream:
            return await asyncio.to_thread(
                converse_with_retry,
                client=client,
                model=model,
                messages=messages,
                max_retries=max_retries,
                system_prompt=system_prompt,
                system_prompt_caching=system_prompt_caching,
                tool_caching=tool_caching,
                ttl_warnings=ttl_warnings,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                guardrail_identifier=guardrail_identifier,
                guardrail_version=guardrail_version,
                guardrail_stream_processing_mode=guardrail_stream_processing_mode,
                trace=trace,
                **kwargs,
            )
        else:
            # Stream chunks incrementally via a queue bridging the sync iterator
            # to an async generator. This avoids buffering the entire response.
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _producer():
                try:
                    response = converse_with_retry(
                        client=client,
                        model=model,
                        messages=messages,
                        max_retries=max_retries,
                        system_prompt=system_prompt,
                        system_prompt_caching=system_prompt_caching,
                        tool_caching=tool_caching,
                        ttl_warnings=ttl_warnings,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stream=True,
                        guardrail_identifier=guardrail_identifier,
                        guardrail_version=guardrail_version,
                        guardrail_stream_processing_mode=guardrail_stream_processing_mode,
                        trace=trace,
                        **kwargs,
                    )
                    for event in response["stream"]:
                        loop.call_soon_threadsafe(queue.put_nowait, event)
                except BaseException as e:
                    loop.call_soon_threadsafe(queue.put_nowait, e)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            thread = loop.run_in_executor(None, _producer)

            async def _async_gen():
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    if isinstance(chunk, BaseException):
                        raise chunk
                    yield chunk
                await thread  # ensure thread completes cleanly

            return _async_gen()


def join_two_dicts(dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Joins two dictionaries, summing shared keys and adding new keys.

    Args:
        dict1: First dictionary
        dict2: Second dictionary

    Returns:
        Joined dictionary

    """
    # These keys should be replaced rather than concatenated
    REPLACE_KEYS = {"toolUseId", "name", "input"}

    new_dict = dict1.copy()
    for key, value in dict2.items():
        if key not in new_dict:
            new_dict[key] = value
        else:
            if isinstance(value, dict):
                new_dict[key] = join_two_dicts(new_dict[key], value)
            elif key in REPLACE_KEYS:
                # Replace instead of concatenate for special keys
                new_dict[key] = value
            else:
                new_dict[key] += value
    return new_dict


class ThinkingDict(TypedDict):
    type: Literal["enabled", "adaptive", "disabled", "between_tools"]
    budget_tokens: NotRequired[int]
    block_binding: NotRequired[dict[str, Any]]
