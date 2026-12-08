import sys
import json
import asyncio
from typing import Optional, Any
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl
from mcp.shared.context import RequestContext
from mcp.types import (
    CreateMessageRequestParams,
    CreateMessageResult,
    TextContent,
    LoggingMessageNotificationParams,
)

class MCPClient:
    def __init__(
        self,
        command: str,
        args: list[str],
        env: Optional[dict] = None,
        llm: Optional[Any] = None,
    ):
        self._command = command
        self._args = args
        self._env = env
        # LLM dùng để trả lời yêu cầu sampling từ server (vd: core.claude.Claude)
        self._llm = llm
        self._session: Optional[ClientSession] = None
        self._exit_stack: AsyncExitStack = AsyncExitStack()

    async def connect(self):
        server_params = StdioServerParameters(
            command=self._command,
            args=self._args,
            env=self._env,
        )
        stdio_transport = await self._exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        _stdio, _write = stdio_transport
        self._session = await self._exit_stack.enter_async_context(
            ClientSession(
                _stdio,
                _write,
                sampling_callback=self.sampling_callback,
                logging_callback=self.logging_callback,
            )
        )
        await self._session.initialize()

    def session(self) -> ClientSession:
        if self._session is None:
            raise ConnectionError(
                "Client session not initialized or cache not populated. Call connect_to_server first."
            )
        return self._session

    async def list_tools(self) -> list[types.Tool]:
        result = await self.session().list_tools()
        return result.tools

    async def call_tool(
        self, tool_name: str, tool_input: dict
    ) -> types.CallToolResult | None:
        return await self.session().call_tool(
            tool_name,
            tool_input,
            progress_callback=self.print_progress_callback,
        )

    async def list_prompts(self) -> list[types.Prompt]:
        result = await self.session().list_prompts()
        return result.prompts

    async def get_prompt(self, prompt_name, args: dict[str, str]):
        result = await self.session().get_prompt(prompt_name, args)
        return result.messages

    async def read_resource(self, uri: str) -> Any:
        result = await self.session().read_resource(AnyUrl(uri))
        resource = result.contents[0]

        if isinstance(resource, types.TextResourceContents):
            if resource.mimeType == "application/json":
                return json.loads(resource.text)

            return resource.text

    async def sampling_callback(
        self, context: RequestContext, params: CreateMessageRequestParams
    ) -> CreateMessageResult:
        if self._llm is None:
            raise RuntimeError(
                "Server yêu cầu sampling nhưng MCPClient chưa được truyền llm"
            )

        # Chuyển SamplingMessage của MCP -> định dạng message mà Claude.chat nhận
        messages = []
        for msg in params.messages:
            if isinstance(msg.content, TextContent):
                messages.append({"role": msg.role, "content": msg.content.text})

        # Claude.chat là hàm đồng bộ -> chạy trong thread để không chặn event loop
        response = await asyncio.to_thread(
            self._llm.chat,
            messages=messages,
            system=params.systemPrompt,
        )
        text = self._llm.text_from_message(response)

        return CreateMessageResult(
            role="assistant",
            model=self._llm.model,
            content=TextContent(type="text", text=text),
            stopReason="endTurn",
        )



    # Server gọi ctx.info(...) / ctx.warning(...) -> client nhận log ở đây
    async def logging_callback(self, params: LoggingMessageNotificationParams):
        print(f"[{params.level}] {params.data}")

    # Server gọi ctx.report_progress(...) -> client nhận tiến độ ở đây
    async def print_progress_callback(
        self, progress: float, total: float | None, message: str | None
    ):
        if total is not None:
            percentage = (progress / total) * 100
            print(f"Progress: {progress}/{total} ({percentage:.1f}%)")
        else:
            print(f"Progress: {progress}")

    async def cleanup(self):
        await self._exit_stack.aclose()
        self._session = None

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.cleanup()




    


# For testing: python mcp_client.py
async def main():
    import os
    from dotenv import load_dotenv
    from core.claude import Claude

    load_dotenv()
    llm = Claude(model=os.getenv("GEMINI_MODEL", ""))

    async with MCPClient(
        # If using Python without UV, update command to 'python' and remove "run" from args.
        command="uv",
        args=["run", "mcp_server.py"],
        llm=llm,
    ) as _client:
        result = await _client.call_tool(
            "summarize", {"text_to_summarize": "lots of text"}
        )
        print(result.content)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
