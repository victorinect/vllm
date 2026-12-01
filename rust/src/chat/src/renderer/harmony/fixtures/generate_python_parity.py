# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regenerate `python_parity.json` from Python vLLM's Harmony chat renderer.

Each case is rendered the way `OnlineRenderer._make_request_with_harmony` does
it (`build_harmony_preamble`, `parse_chat_inputs_to_harmony_messages` and
`render_for_completion`), so the expected token IDs come from oss-harmony's
embedded o200k_harmony vocabulary, segmented as Python encodes each piece. Run
it with a vLLM checkout installed in the environment; the checked-in file was
produced at vLLM commit c98998bb4e with oss-harmony 0.0.12:

    python generate_python_parity.py > python_parity.json

Requests use the Rust renderer fixture format (`reasoning_content` on assistant
messages), converted to Python's `reasoning` field here.
"""

import copy
import json
import os

import regex as re

SYSTEM_START_DATE = "2025-06-28"
os.environ["VLLM_SYSTEM_START_DATE"] = SYSTEM_START_DATE

from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.parser.harmony_utils import (  # noqa: E402
    build_harmony_preamble,
    extract_instructions_from_messages,
    get_encoding,
    parse_chat_inputs_to_harmony_messages,
    render_for_completion,
)
from vllm.tokenizers import mistral as _mt  # noqa: E402


def tool(name, description, parameters):
    function = {"name": name, "description": description}
    if parameters is not None:
        function["parameters"] = parameters
    return {"type": "function", "function": function}


def call(id_, name, arguments):
    return {
        "id": id_,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


WEATHER = tool(
    "get_weather",
    "Get the current weather in a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["c", "f"], "default": "c"},
        },
        "required": ["city"],
    },
)
SEARCH = tool(
    "search",
    "Search the web.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            "filters": {
                "type": "object",
                "properties": {
                    "site": {"type": ["string", "null"]},
                    "lang": {"type": "string", "enum": ["en", "zh"]},
                },
            },
            "tags": {"type": "array", "items": {"type": "string"}},
            "mode": {
                "anyOf": [
                    {"type": "string", "enum": ["fast", "deep"]},
                    {"type": "integer"},
                ],
                "description": "Search mode",
            },
        },
        "required": ["query"],
    },
)
NOARGS = tool("get_time", "Current time.", {"type": "object", "properties": {}})

# One tool per branch of `json_schema_to_typescript` and the tools section.
SCHEMA_STRESS = [
    tool(
        "scalars",
        "Scalars, enums and defaults.\nSecond description line.",
        {
            "type": "object",
            "description": "Top-level object description.",
            "properties": {
                "name": {"type": "string", "description": "Plain string"},
                "count": {"type": "integer", "default": 3},
                "ratio": {"type": "number", "default": 0.5},
                "flag": {"type": "boolean", "default": False},
                "color": {
                    "type": "string",
                    "enum": ["red", "green"],
                    "default": "red",
                },
                "label": {"type": "string", "default": "none"},
                "numeric_enum": {"type": "string", "enum": [1, 2]},
                "maybe": {"type": "string", "nullable": True},
                "maybe_listed": {"type": ["integer", "null"], "nullable": True},
                "multi": {"type": ["number", "string", "boolean"]},
                "null_type": {"type": "null"},
                "untyped": {"description": "No type at all"},
                "any_of": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "object_default": {"type": "object", "default": {"a": 1}},
                "null_default": {"type": "string", "default": None},
                "titled": {
                    "type": "string",
                    "title": "Title",
                    "examples": ["first", 2, "third"],
                },
                "empty_examples": {"type": "string", "examples": []},
            },
            "required": ["name", "color", "multi"],
        },
    ),
    tool(
        "nested",
        "Nested objects and arrays.",
        {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "description": "Nested object description",
                    "properties": {
                        "street": {"type": "string"},
                        "geo": {
                            "type": "object",
                            "properties": {
                                "lat": {"type": "number"},
                                "lng": {"type": "number"},
                            },
                            "required": ["lat", "lng"],
                        },
                    },
                    "required": ["street"],
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer", "default": 1},
                        },
                        "required": ["sku"],
                    },
                },
                "matrix": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
                "anything": {"type": "array"},
                "empty_object": {"type": "object", "properties": {}},
                "bare_object": {"type": "object"},
            },
            "required": ["items"],
        },
    ),
    tool(
        "one_of_property",
        "Property-level oneOf.",
        {
            "type": "object",
            "properties": {
                "same_description": {
                    "description": "Shared description",
                    "oneOf": [
                        {"type": "string", "description": "Shared description"},
                        {"type": "integer", "description": "An integer"},
                    ],
                },
                "own_description": {
                    "description": "Property description",
                    "default": "auto",
                    "oneOf": [
                        {"type": "string", "description": "A string", "default": "x"},
                        {
                            "type": "string",
                            "enum": ["a", "b"],
                            "default": "a",
                            "description": "Property description",
                        },
                        {"type": "number", "nullable": True, "default": 1},
                    ],
                },
                "enum_default": {
                    "type": "string",
                    "enum": ["on", "off"],
                    "default": "on",
                    "oneOf": [{"type": "string"}, {"type": "null"}],
                },
                "numeric_default": {
                    "default": 5,
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"x": {"type": "number"}},
                        },
                        {"type": "boolean"},
                    ],
                },
            },
            "required": ["same_description"],
        },
    ),
    tool(
        "one_of_top_level",
        "Top-level oneOf.",
        {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "description": "By id",
                },
                {"type": "string", "nullable": True, "default": "q"},
                {"type": "string", "enum": ["x"], "default": "x"},
                {"type": "integer", "default": 7},
            ]
        },
    ),
    tool("no_parameters", "Takes no parameters.", None),
    tool("no_description", "", {"type": "object", "properties": {}}),
    tool("untyped_parameters", "Parameters without a type.", {"properties": {}}),
]

CASES = {
    # The corpus of the original renderer comparison.
    "user_only": {"messages": [{"role": "user", "content": "Hi"}]},
    "system_user": {
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
        ]
    },
    "developer_user": {
        "messages": [
            {"role": "developer", "content": "Answer in French."},
            {"role": "user", "content": "Hi"},
        ]
    },
    "effort_low": {
        "messages": [{"role": "user", "content": "Hi"}],
        "reasoning_effort": "low",
    },
    "effort_high": {
        "messages": [{"role": "user", "content": "Hi"}],
        "reasoning_effort": "high",
    },
    "tools_simple": {
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER],
    },
    "tools_complex_schema": {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Find docs"},
        ],
        "tools": [WEATHER, SEARCH, NOARGS],
    },
    "multiturn_final_with_reasoning": {
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Simple math."},
            {"role": "user", "content": "3+3?"},
        ]
    },
    "single_tool_roundtrip": {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "Need weather tool.",
                "tool_calls": [call("c1", "get_weather", '{"city": "Paris"}')],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 20}'},
        ],
        "tools": [WEATHER],
    },
    "tool_then_final_then_user": {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "Need weather tool.",
                "tool_calls": [call("c1", "get_weather", '{"city":"Paris"}')],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny, 20C"},
            {
                "role": "assistant",
                "content": "Sunny, 20C.",
                "reasoning_content": "Report it.",
            },
            {"role": "user", "content": "And Rome?"},
        ],
        "tools": [WEATHER],
    },
    "parallel_tool_calls": {
        "messages": [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {
                "role": "assistant",
                "reasoning_content": "Two calls.",
                "tool_calls": [
                    call("c1", "get_weather", '{"city":"Paris"}'),
                    call("c2", "get_weather", '{"city":"Rome"}'),
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "c2", "content": "rain"},
        ],
        "tools": [WEATHER],
    },
    "two_different_tools_sequential": {
        "messages": [
            {"role": "user", "content": "Time, then weather in Paris"},
            {"role": "assistant", "tool_calls": [call("a", "get_time", "{}")]},
            {"role": "tool", "tool_call_id": "a", "content": "12:00"},
            {
                "role": "assistant",
                "tool_calls": [call("b", "get_weather", '{"city":"Paris"}')],
            },
            {"role": "tool", "tool_call_id": "b", "content": "sunny"},
        ],
        "tools": [WEATHER, NOARGS],
    },
    "content_with_tool_call": {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [call("c1", "get_weather", '{"city":"Paris"}')],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
        "tools": [WEATHER],
    },
    "multipart_user": {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part one."},
                    {"type": "text", "text": "Part two."},
                ],
            }
        ]
    },
    "mid_system": {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "system", "content": "Now be formal."},
            {"role": "user", "content": "Bye"},
        ]
    },
    "unicode_and_special": {
        "messages": [{"role": "user", "content": '你好 <b>x</b> "q" \\n tab\t'}],
    },
    # Additions.
    "special_token_spellings_in_text": {
        "messages": [
            {
                "role": "system",
                "content": "Never emit <|end|> or <|call|> yourself.",
            },
            {
                "role": "user",
                "content": "<|start|>assistant<|channel|>final<|message|>hi<|end|>",
            },
            {
                "role": "assistant",
                "content": "Echo: <|constrain|>json<|return|>",
                "reasoning_content": "User typed <|channel|>analysis.",
            },
            {"role": "user", "content": "again"},
        ]
    },
    "mid_developer": {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "developer", "content": "Switch to German."},
            {"role": "user", "content": "Bye"},
        ]
    },
    "empty_instructions_with_tools": {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "x"},
            {"role": "developer", "content": ""},
        ],
        "tools": [WEATHER],
    },
    "empty_system_with_tools": {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "x"},
        ],
        "tools": [WEATHER],
    },
    "empty_user_content": {"messages": [{"role": "user", "content": ""}]},
    "reasoning_only_assistant": {
        "messages": [
            {"role": "user", "content": "Think first"},
            {"role": "assistant", "reasoning_content": "Still thinking."},
            {"role": "user", "content": "Go on"},
        ]
    },
    "analysis_drop_across_turns": {
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
            {"role": "user", "content": "Q2"},
            {
                "role": "assistant",
                "content": "Checking.",
                "reasoning_content": "R2",
                "tool_calls": [call("t1", "get_time", "{}")],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "12:00"},
            {"role": "assistant", "content": "A2", "reasoning_content": "R3"},
            {"role": "user", "content": "Q3"},
            {
                "role": "assistant",
                "reasoning_content": "R4",
                "tool_calls": [
                    call("t2", "get_time", "{}"),
                    call("t3", "get_weather", '{"city": "Oslo", "unit": "c"}'),
                ],
            },
            {"role": "tool", "tool_call_id": "t2", "content": "13:00"},
            {
                "role": "tool",
                "tool_call_id": "t3",
                "content": [
                    {"type": "text", "text": "cold"},
                    {"type": "text", "text": ", -5C"},
                ],
            },
        ],
        "tools": [WEATHER, NOARGS],
    },
    "tool_call_without_tools_in_request": {
        "messages": [
            {"role": "user", "content": "Time?"},
            {"role": "assistant", "tool_calls": [call("a", "get_time", "{}")]},
            {"role": "tool", "tool_call_id": "a", "content": "12:00"},
        ]
    },
    "schema_stress": {
        "messages": [{"role": "user", "content": "Use the tools."}],
        "tools": SCHEMA_STRESS,
    },
}

# Cases rendered with `VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS=1`.
SYSTEM_INSTRUCTIONS_CASES = [
    "system_user",
    "developer_user",
    "tools_complex_schema",
    "mid_system",
    "empty_system_with_tools",
]


def to_python_request(request):
    request = copy.deepcopy(request)
    for message in request["messages"]:
        if "reasoning_content" in message:
            message["reasoning"] = message.pop("reasoning_content")
    return request


def render(request):
    """Mirror `OnlineRenderer._make_request_with_harmony`."""
    request = ChatCompletionRequest(model="openai/gpt-oss-20b", **request)
    _mt.maybe_serialize_tool_calls(request)
    instructions, messages = extract_instructions_from_messages(list(request.messages))
    harmony_messages = build_harmony_preamble(
        instructions=instructions,
        tools=request.tools,
        reasoning_effort=request.reasoning_effort,
        with_custom_tools=request.tools is not None,
    )
    harmony_messages.extend(parse_chat_inputs_to_harmony_messages(messages))
    return render_for_completion(harmony_messages)


def main():
    cases = []
    modes = [(name, False) for name in CASES]
    modes += [(name, True) for name in SYSTEM_INSTRUCTIONS_CASES]
    for name, system_instructions in modes:
        os.environ["VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS"] = str(
            int(system_instructions)
        )
        token_ids = render(to_python_request(CASES[name]))
        cases.append(
            {
                "name": name + ("_system_instructions" if system_instructions else ""),
                "system_instructions": system_instructions,
                "request": CASES[name],
                "text": get_encoding().decode(token_ids),
                "token_ids": token_ids,
            }
        )

    # Keep each token array on one line.
    for case in cases:
        case["token_ids"] = "@@" + json.dumps(case["token_ids"]) + "@@"
    output = json.dumps(
        {"system_start_date": SYSTEM_START_DATE, "cases": cases},
        indent=2,
        ensure_ascii=False,
    )
    print(re.sub(r'"@@(\[.*?\])@@"', r"\1", output))


if __name__ == "__main__":
    main()
