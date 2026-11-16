"""
Adapter: giữ nguyên interface lớp `Claude` của khóa học, nhưng bên trong gọi
Google Gemini qua endpoint tương thích OpenAI.

- Đầu vào: messages / tools theo định dạng Anthropic (như code khóa học).
- Đầu ra: `anthropic.types.Message` (có .content, .stop_reason, ...)
=> chat.py, tools.py, cli_chat.py không cần sửa.
"""

import json
import os
import uuid

from anthropic.types import Message, TextBlock, ToolUseBlock, Usage
from openai import OpenAI

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _to_dict(block):
    """Chuyển block (pydantic object của anthropic hoặc dict) thành dict."""
    if isinstance(block, dict):
        return block
    if hasattr(block, "model_dump"):
        return block.model_dump()
    return dict(block)


def _tool_result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            item = _to_dict(item)
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)
    return json.dumps(content, default=str)


class Claude:
    def __init__(self, model: str):
        self.client = OpenAI(
            api_key=os.getenv("GEMINI_API_KEY"),
            base_url=GEMINI_BASE_URL,
            timeout=60,      # tránh treo vô hạn nếu model không phản hồi
            # SDK tự retry khi gặp 429/503 (exponential backoff, tôn trọng
            # header Retry-After) -> giúp vượt qua giới hạn RPM của free tier
            max_retries=5,
        )
        self.model = model
        # Gemini yêu cầu gửi lại "thought signature" kèm mỗi tool call.
        # Lưu theo tool_call id để gửi lại ở lượt sau.
        self._tool_call_extra: dict[str, dict] = {}

    # ---------- Giữ nguyên các helper như khóa học ----------

    def add_user_message(self, messages: list, message):
        user_message = {
            "role": "user",
            "content": message.content
            if isinstance(message, Message)
            else message,
        }
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        assistant_message = {
            "role": "assistant",
            "content": message.content
            if isinstance(message, Message)
            else message,
        }
        messages.append(assistant_message)

    def text_from_message(self, message: Message):
        return "\n".join(
            [block.text for block in message.content if block.type == "text"]
        )

    # ---------- Chuyển đổi Anthropic -> OpenAI ----------

    def _convert_messages(self, messages: list, system=None) -> list:
        out = []
        if system:
            out.append({"role": "system", "content": system})

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue

            blocks = [_to_dict(b) for b in content]

            if role == "assistant":
                texts = [b["text"] for b in blocks if b.get("type") == "text"]
                tool_calls = []
                for b in blocks:
                    if b.get("type") != "tool_use":
                        continue
                    call = {
                        "id": b["id"],
                        "type": "function",
                        "function": {
                            "name": b["name"],
                            "arguments": json.dumps(b.get("input") or {}),
                        },
                    }
                    extra = self._tool_call_extra.get(b["id"])
                    if extra:
                        call["extra_content"] = extra
                    tool_calls.append(call)

                oa_msg = {
                    "role": "assistant",
                    "content": "\n".join(texts) if texts else None,
                }
                if tool_calls:
                    oa_msg["tool_calls"] = tool_calls
                out.append(oa_msg)
            else:
                texts = []
                for b in blocks:
                    if b.get("type") == "tool_result":
                        out.append(
                            {
                                "role": "tool",
                                "tool_call_id": b["tool_use_id"],
                                "content": _tool_result_text(b.get("content")),
                            }
                        )
                    elif b.get("type") == "text":
                        texts.append(b["text"])
                if texts:
                    out.append({"role": "user", "content": "\n".join(texts)})
        return out

    @staticmethod
    def _convert_tools(tools: list) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description") or "",
                    "parameters": t.get("input_schema")
                    or {"type": "object", "properties": {}},
                },
            }
            for t in tools
        ]

    # ---------- Chuyển đổi OpenAI -> Anthropic Message ----------

    def _to_anthropic_message(self, completion) -> Message:
        choice = completion.choices[0]
        msg = choice.message
        content = []

        if msg.content:
            content.append(TextBlock(type="text", text=msg.content))

        for call in msg.tool_calls or []:
            call_id = call.id or f"call_{uuid.uuid4().hex[:12]}"
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            extra = getattr(call, "extra_content", None) or (
                call.model_extra or {}
            ).get("extra_content")
            if extra:
                self._tool_call_extra[call_id] = extra
            content.append(
                ToolUseBlock(
                    type="tool_use", id=call_id, name=call.function.name, input=args
                )
            )

        has_tool_use = any(b.type == "tool_use" for b in content)
        if has_tool_use:
            stop_reason = "tool_use"
        elif choice.finish_reason == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        usage = completion.usage
        return Message(
            id=completion.id or f"msg_{uuid.uuid4().hex}",
            type="message",
            role="assistant",
            model=self.model,
            content=content,
            stop_reason=stop_reason,
            stop_sequence=None,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
        )

    # ---------- Gọi model ----------

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=[],
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> Message:
        params = {
            "model": self.model,
            "max_tokens": 8000,
            "messages": self._convert_messages(messages, system),
            "temperature": temperature,
        }

        if stop_sequences:
            params["stop"] = stop_sequences

        if tools:
            params["tools"] = self._convert_tools(tools)

        # Gemini tự "thinking"; tham số này chỉ chỉnh mức độ
        if thinking:
            params["reasoning_effort"] = "high"

        completion = self.client.chat.completions.create(**params)
        return self._to_anthropic_message(completion)
