"""Native XML tool syntax for the same actions used by the JSON runtime."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from .agent import MAX_COMMAND_CHARS, MAX_RESPONSE_CHARS, SYSTEM_PROMPT, _SCHEMAS, _parse_action
from .sandbox import repo_path

NATIVE_SYSTEM_PROMPT = """You are a local coding agent. Work only on the supplied repository in /workspace.
Respond with exactly one <tool_call> containing one <function=NAME> and its <parameter=NAME> blocks.
Put tags and parameter values on separate lines. Use the tools below and include no other text.
Use repository-relative paths. The exec cwd is optional and defaults to the repository root.
Edit requires nonempty old text that occurs exactly once. Use empty new text to delete a match.
Test runs the task's public command, when available. Submit captures the current
text files and ends the episode. An episode without submit has no candidate."""

_TOOL_DESCRIPTIONS = {
    "list": "List a repository directory. Use . for the repository root.",
    "read": "Read a repository text file.",
    "write": "Write the entire content of a repository text file.",
    "edit": "Replace a single exact occurrence of old text with new text in a repository file.",
    "exec": "Run a shell command in the sandbox from an optional repository directory.",
    "test": "Run the task's public test command if supplied.",
    "submit": "Capture the current repository text files and end the episode.",
}
_CALL_START = re.compile(r"<tool_call>\n<function=([a-z_]+)>\n")
_CALL_END = "</function>\n</tool_call>"
_PARAMETER_START = re.compile(r"<parameter=([a-z_]+)>\n")
_PARAMETER_END = "\n</parameter>\n"
_OBSERVATION_PREFIX = "Tool observation:\n"
_EMPTY_THINKING = re.compile(r"<think(?:ing)?>\s*</think(?:ing)?>(?=\s*$)")


def strip_empty_thinking(text: str, *, enable_thinking: bool) -> str:
    """Remove a trailing empty reasoning block from a rendered prompt."""
    if enable_thinking:
        return text
    return _EMPTY_THINKING.sub("", text)


def native_tool_definitions() -> list[dict]:
    """Return fresh chat-template tool definitions for the runtime action schemas."""
    tools = []
    for name, (required, optional) in _SCHEMAS.items():
        properties = {key: {"type": "string"} for key in sorted(required | optional)}
        if name == "exec":
            properties["command"].update(minLength=1, maxLength=MAX_COMMAND_CHARS)
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": _TOOL_DESCRIPTIONS[name],
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": sorted(required),
                    "additionalProperties": False,
                },
            },
        })
    return tools


def _validated_call(text: str) -> tuple[dict[str, str], dict[str, str]]:
    if len(text) > MAX_RESPONSE_CHARS:
        raise ValueError(f"response exceeds {MAX_RESPONSE_CHARS} characters")
    text = text.strip(" \t\r\n")
    call = _CALL_START.match(text)
    if call is None or not text.endswith(_CALL_END):
        raise ValueError("expected one complete native tool call")

    arguments: dict[str, str] = {}
    position = call.end()
    end = len(text) - len(_CALL_END)
    while position < end:
        parameter = _PARAMETER_START.match(text, position, end)
        if parameter is None:
            raise ValueError("expected a native tool parameter")
        value_end = text.find(_PARAMETER_END, parameter.end(), end)
        if value_end == -1:
            raise ValueError("expected a complete native tool parameter")
        key = parameter[1]
        if key in arguments or key == "action":
            raise ValueError(f"invalid or duplicate parameter {key!r}")
        arguments[key] = text[parameter.end():value_end]
        position = value_end + len(_PARAMETER_END)

    action = {"action": call[1], **arguments}
    if call[1] == "exec" and "cwd" in arguments:
        cwd = arguments["cwd"]
        if cwd == "/workspace":
            cwd = "."
        elif cwd.startswith("/workspace/"):
            cwd = repo_path(cwd.removeprefix("/workspace/"))
        action["cwd"] = repo_path(cwd, directory=True)
    validated = _parse_action(json.dumps(action, ensure_ascii=False, separators=(",", ":")))
    return validated, arguments


def parse_native_action(text: str) -> dict[str, str]:
    """Translate a single complete XML call into a validated runtime action."""
    action, _ = _validated_call(text)
    return action


def native_prompt_ids(tokenizer, messages: Sequence[dict[str, str]], *, enable_thinking: bool = False) -> list[int]:
    """Render the runtime transcript with the checkpoint's tool-aware chat template."""
    native_messages = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role == "system" and content == SYSTEM_PROMPT:
            content = NATIVE_SYSTEM_PROMPT
        elif role == "assistant":
            try:
                action, arguments = _validated_call(content)
            except ValueError:
                pass  # Keep malformed output visible with its tool error on the next turn.
            else:
                native_messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "type": "function",
                        "function": {"name": action["action"], "arguments": arguments},
                    }],
                })
                continue
        elif role == "user" and native_messages and native_messages[-1]["role"] == "assistant":
            if content.startswith(_OBSERVATION_PREFIX):
                role, content = "tool", content.removeprefix(_OBSERVATION_PREFIX)
        if role == "tool":
            # A text block also lets the template wrap output containing a literal <tool_response>.
            content = [{"type": "text", "text": content}]
        native_messages.append({"role": role, "content": content})

    text = tokenizer.apply_chat_template(
        native_messages,
        tools=native_tool_definitions(),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer.encode(strip_empty_thinking(text, enable_thinking=enable_thinking),
                            add_special_tokens=False)
