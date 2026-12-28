import logging
from typing import Any, Dict, List, Optional

from mcp.client.session import ClientSession
from mcp.server.mcpserver import MCPServer, Context
from pydantic import BaseModel

from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow
from llama_index.tools.mcp.base import McpToolSpec, patch_sync
from llama_index.tools.mcp.client import BasicMCPClient


def get_tools_from_mcp_url(
    command_or_url: str,
    client: Optional[ClientSession] = None,
    allowed_tools: Optional[List[str]] = None,
    global_partial_params: Optional[Dict[str, Any]] = None,
    partial_params_by_tool: Optional[Dict[str, Dict[str, Any]]] = None,
    include_resources: bool = False,
) -> List[FunctionTool]:
    """
    Get tools from an MCP server or command.

    Args:
        command_or_url: The command to run or the URL to connect to.
        client (optional): The client to use to connect to the MCP server.
        allowed_tools (optional): The tool names to allow from the MCP server.
        global_partial_params: A dict of params to apply to all tools globally.
        partial_params_by_tool: A dict mapping tool names to param overrides.
                                Values override global_partial_params. Use None as a value to remove a global param for a specific tool.
        include_resources (optional): Whether to include resources in the tool list.

    """
    return patch_sync(aget_tools_from_mcp_url)(
        command_or_url,
        client=client,
        allowed_tools=allowed_tools,
        global_partial_params=global_partial_params,
        partial_params_by_tool=partial_params_by_tool,
        include_resources=include_resources,
    )


async def aget_tools_from_mcp_url(
    command_or_url: str,
    client: Optional[ClientSession] = None,
    allowed_tools: Optional[List[str]] = None,
    global_partial_params: Optional[Dict[str, Any]] = None,
    partial_params_by_tool: Optional[Dict[str, Dict[str, Any]]] = None,
    include_resources: bool = False,
) -> List[FunctionTool]:
    """
    Get tools from an MCP server or command.

    Args:
        command_or_url: The command to run or the URL to connect to.
        client (optional): The client to use to connect to the MCP server.
        allowed_tools (optional): The tool names to allow from the MCP server.
        global_partial_params: A dict of params to apply to all tools globally.
        partial_params_by_tool: A dict mapping tool names to param overrides.
                                Values override global_partial_params. Use None as a value to remove a global param for a specific tool.
        include_resources (optional): Whether to include resources in the tool list.

    """
    owned_http_client = None
    if client is None:
        client = BasicMCPClient(command_or_url)
        owned_http_client = client.http_client

    tools: List[FunctionTool] = []
    try:
        tool_spec = McpToolSpec(
            client,
            allowed_tools=allowed_tools,
            global_partial_params=global_partial_params,
            partial_params_by_tool=partial_params_by_tool,
            include_resources=include_resources,
        )
        tools = await tool_spec.to_tool_list_async()
    finally:
        # Returned tools capture the client for subsequent calls.
        if owned_http_client is not None and not tools:
            try:
                await owned_http_client.aclose()
            except Exception:
                logging.getLogger(__name__).warning(
                    "Failed to close MCP discovery client", exc_info=True
                )
    return tools


def workflow_as_mcp(
    workflow: Workflow,
    workflow_name: Optional[str] = None,
    workflow_description: Optional[str] = None,
    start_event_model: Optional[BaseModel] = None,
    **mcp_server_init_kwargs: Any,
) -> MCPServer:
    """
    Convert a workflow to an MCP app.

    This will convert any `Workflow` to an MCP app. It will expose the workflow as a tool
    within MCP, which will

    Args:
        workflow:
            The workflow to convert.
        workflow_name (optional):
            The name of the workflow. Defaults to the workflow class name.
        workflow_description (optional):
            The description of the workflow. Defaults to the workflow docstring.
        start_event_model (optional):
            The start event model of the workflow. Can be a `BaseModel` or a `StartEvent` class.
            Defaults to the workflow's custom `StartEvent` class.
        **mcp_server_init_kwargs:
            Additional keyword arguments to pass to the MCPServer constructor.

    Returns:
        The MCP app object.

    """
    app = MCPServer(**mcp_server_init_kwargs)

    # Dynamically get the start event class -- this is a bit of a hack
    StartEventCLS = start_event_model or workflow._start_event_class
    if StartEventCLS == StartEvent:
        raise ValueError(
            "Must declare a custom StartEvent class in your workflow or provide a start_event_model."
        )

    # Get the workflow name and description
    workflow_name = workflow_name or workflow.__class__.__name__
    workflow_description = workflow_description or workflow.__doc__

    @app.tool(name=workflow_name, description=workflow_description)
    async def _workflow_tool(run_args: StartEventCLS, context: Context) -> Any:
        # Handle edge cases where the start event is an Event or a BaseModel
        # If the workflow does not have a custom StartEvent class, then we need to handle the event differently

        if isinstance(run_args, Event) and workflow._start_event_class != StartEvent:
            handler = workflow.run(start_event=run_args)
        elif isinstance(run_args, BaseModel):
            handler = workflow.run(**run_args.model_dump())
        elif isinstance(run_args, dict):
            start_event = StartEventCLS.model_validate(run_args)
            handler = workflow.run(start_event=start_event)
        else:
            raise ValueError(f"Invalid start event type: {type(run_args)}")

        async for event in handler.stream_events():
            if not isinstance(event, StopEvent):
                await context.log("info", data=event.model_dump_json())

        return await handler

    return app
