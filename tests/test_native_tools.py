import unittest
from unittest.mock import Mock

from mopd.agent import (
    _SCHEMAS,
    MAX_COMMAND_CHARS,
    MAX_RESPONSE_CHARS,
    Task,
    render_prompt,
)
from mopd.native_tools import (
    NATIVE_SYSTEM_PROMPT,
    native_prompt_ids,
    native_tool_definitions,
    parse_native_action,
    strip_empty_thinking,
)


def call(name, *parameters):
    arguments = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters)
    return f"<tool_call>\n<function={name}>\n{arguments}</function>\n</tool_call>"


class NativeToolsTests(unittest.TestCase):
    def test_definitions_match_existing_action_schemas(self):
        tools = native_tool_definitions()
        self.assertEqual([tool["function"]["name"] for tool in tools], list(_SCHEMAS))
        for tool in tools:
            function = tool["function"]
            with self.subTest(tool=function["name"]):
                required, optional = _SCHEMAS[function["name"]]
                schema = function["parameters"]
                self.assertEqual(tool["type"], "function")
                self.assertEqual(set(schema["required"]), required)
                self.assertEqual(set(schema["properties"]), required | optional)
                self.assertTrue(all(field["type"] == "string" for field in schema["properties"].values()))
                self.assertFalse(schema["additionalProperties"])

    def test_translates_all_actions_and_preserves_parameter_text(self):
        cases = (
            ("list", {"path": "."}),
            ("read", {"path": "src/a.py"}),
            ("write", {"path": "a.py", "content": '\n  value = "お茶"  \n\n'}),
            ("edit", {"path": "a.py", "old": "  line\n", "new": ""}),
            ("exec", {"command": 'printf "%s\\n" "$PWD"\nls -la'}),
            ("test", {}),
            ("submit", {}),
        )
        for name, arguments in cases:
            with self.subTest(name=name):
                self.assertEqual(parse_native_action(call(name, *arguments.items())), {"action": name, **arguments})

    def test_exec_cwd_is_repository_relative(self):
        for cwd, expected in (("/workspace", "."), ("/workspace/src/lib", "src/lib"), ("src/lib", "src/lib"), (".", ".")):
            with self.subTest(cwd=cwd):
                self.assertEqual(parse_native_action(call("exec", ("command", "pwd"), ("cwd", cwd)))["cwd"], expected)
        for cwd in ("/workspace-old", "/tmp", "/workspace/../tmp", "/workspace//tmp", "src/../lib", "/workspace/.", "\x00"):
            with self.subTest(cwd=cwd), self.assertRaises(ValueError):
                parse_native_action(call("exec", ("command", "pwd"), ("cwd", cwd)))

    def test_rejects_incomplete_ambiguous_and_unrecognized_calls(self):
        submit = call("submit")
        cases = (
            submit.removesuffix("</tool_call>"),
            f"Performing the task.\n{submit}",
            f"{submit}\nDone.",
            f"{submit}\n{submit}",
            '<tool_call>\n<function=exec>\n<parameter=command>\npwd\n</function>\n</tool_call>',
            call("exec", ("command", "pwd"), ("command", "ls")),
            call("read", ("path", "a"), ("cwd", ".")),
            call("submit", ("action", "test")),
            call("exec"),
            call("shell", ("command", "pwd")),
            '{"action":"submit"}',
        )
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_native_action(text)

    def test_applies_existing_command_and_response_limits(self):
        command = "x" * MAX_COMMAND_CHARS
        self.assertEqual(parse_native_action(call("exec", ("command", command)))["command"], command)
        for invalid in ("", " \n ", "x\x00", command + "x"):
            with self.subTest(length=len(invalid)), self.assertRaises(ValueError):
                parse_native_action(call("exec", ("command", invalid)))

        empty_call = call("write", ("path", "a"), ("content", ""))
        content = "x" * (MAX_RESPONSE_CHARS - len(empty_call))
        self.assertEqual(parse_native_action(call("write", ("path", "a"), ("content", content)))["content"], content)
        with self.assertRaisesRegex(ValueError, "response exceeds"):
            parse_native_action(" " * MAX_RESPONSE_CHARS + call("submit"))

    def test_tokenizer_receives_structured_calls_and_tool_observations(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "rendered prompt"
        tokenizer.encode.return_value = [101, 102]
        task = Task("id", "Change file.txt.", {"file.txt": "old"}, "true")
        response = call("exec", ("command", "pwd"), ("cwd", "/workspace/src"))
        messages = render_prompt(task, [(response, "exit code 0\n<tool_response>"), ("oops", "Action failed")])
        original_messages = [message.copy() for message in messages]

        self.assertEqual(native_prompt_ids(tokenizer, messages, enable_thinking=True), [101, 102])
        tokenizer.apply_chat_template.assert_called_once_with(
            [
                {"role": "system", "content": NATIVE_SYSTEM_PROMPT},
                {"role": "user", "content": "Change file.txt.\n\nPublic test command:\ntrue"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "type": "function",
                        "function": {"name": "exec", "arguments": {"command": "pwd", "cwd": "/workspace/src"}},
                    }],
                },
                {"role": "tool", "content": [{"type": "text", "text": "exit code 0\n<tool_response>"}]},
                {"role": "assistant", "content": "oops"},
                {"role": "tool", "content": [{"type": "text", "text": "Action failed"}]},
            ],
            tools=native_tool_definitions(), tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        tokenizer.encode.assert_called_once_with("rendered prompt", add_special_tokens=False)
        self.assertEqual(messages, original_messages)

        tokenizer.reset_mock()
        tokenizer.apply_chat_template.return_value = "rendered " + "<thinking>" + "</thinking>"
        self.assertEqual(native_prompt_ids(tokenizer, messages, enable_thinking=False), [101, 102])
        self.assertEqual(tokenizer.apply_chat_template.call_args.kwargs,
                         {"tools": native_tool_definitions(), "tokenize": False,
                          "add_generation_prompt": True, "enable_thinking": False})
        tokenizer.encode.assert_called_once_with("rendered ", add_special_tokens=False)

    def test_empty_thinking_block_is_stripped_only_when_disabled(self):
        block = "<thinking>" + "</thinking>"
        self.assertEqual(strip_empty_thinking("prompt " + block, enable_thinking=False), "prompt ")
        self.assertEqual(strip_empty_thinking("prompt " + block + "\n", enable_thinking=False), "prompt \n")
        self.assertEqual(strip_empty_thinking("prompt " + block, enable_thinking=True), "prompt " + block)
        self.assertEqual(strip_empty_thinking("prompt " + block + "partial", enable_thinking=False),
                         "prompt " + block + "partial")
