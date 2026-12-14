import json

from groq import BadRequestError, Groq

from config import (
    MODEL,
    MAX_AGENT_STEPS,
    MAX_TOOL_OUTPUT,
    require_groq_api_key,
)

from prompts import build_system_prompt

from tools import (
    TOOL_SCHEMAS,
    execute_tool,
)

from context_manager import (
    compress_context,
    normalize_message,
)

client = Groq(
    api_key=require_groq_api_key()
)


messages = [
    {
        "role": "system",
        "content": build_system_prompt()
    }
]


TOOL_ARGUMENT_RETRY_PROMPT = """
Your previous tool call could not be parsed. Retry the request using only the
parameters declared in the selected tool schema and valid JSON. For
execute_shell, provide only the command parameter.
"""


def limit_tool_output(result: str) -> str:
    """Keep individual tool results within the configured context budget."""
    if len(result) <= MAX_TOOL_OUTPUT:
        return result

    return (
        result[:MAX_TOOL_OUTPUT]
        + "\n\n[Tool output truncated to preserve the context budget.]"
    )


def create_completion():
    """Request a model response and retry one malformed tool call."""
    request_options = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "reasoning_effort": "medium",
    }

    try:
        return client.chat.completions.create(**request_options)
    except BadRequestError as error:
        if "Failed to parse tool call arguments as JSON" not in str(error):
            raise

    retry_options = {
        **request_options,
        "messages": [
            *messages,
            {
                "role": "system",
                "content": TOOL_ARGUMENT_RETRY_PROMPT,
            },
        ],
    }
    return client.chat.completions.create(**retry_options)


def run_agent(user_message: str) -> str:
    global messages

    messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    messages = compress_context(
        client=client,
        model=MODEL,
        messages=messages,
    )

    for step in range(
        MAX_AGENT_STEPS
    ):

        try:
            response = create_completion()
        except BadRequestError as error:
            if "Failed to parse tool call arguments as JSON" in str(error):
                return (
                    "The requested command could not be formatted correctly. "
                    "Please try again with a shorter command."
                )
            raise

        message = (
            response
            .choices[0]
            .message
        )

        normalized = normalize_message(
            message
        )

        messages.append(
            normalized
        )

        tool_calls = (
            message.tool_calls
        )

        if not tool_calls:
            return (
                message.content
                or ""
            )

        for tool_call in tool_calls:

            tool_name = (
                tool_call
                .function
                .name
            )

            try:

                arguments = json.loads(
                    tool_call
                    .function
                    .arguments
                )

                print(
                    f"\n[TOOL] "
                    f"{tool_name}"
                )

                print(
                    f"[ARGS] "
                    f"{arguments}"
                )

                result = (
                    execute_tool(
                        tool_name,
                        arguments
                    )
                )

                result = limit_tool_output(result)

            except Exception as e:

                result = (
                    f"Tool execution error: {e}"
                )

            print(
                f"[RESULT]\n"
                f"{result[:1000]}"
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": (
                        tool_call.id
                    ),
                    "name": tool_name,
                    "content": result,
                }
            )

        messages = compress_context(
            client=client,
            model=MODEL,
            messages=messages,
        )

    return (
        "The maximum number of agent steps "
        "has been reached."
    )

def main():

    print()
    print("=" * 60)
    print("MY HERMES — GROQ AGENT")
    print("=" * 60)

    print(
        "\nType 'exit' to quit.\n"
    )

    while True:

        user_input = input(
            "\nYou > "
        ).strip()

        if not user_input:
            continue

        if user_input.lower() in {
            "exit",
            "quit",
            "/exit"
        }:
            break

        try:

            answer = run_agent(
                user_input
            )

            print(
                f"\nHermes > {answer}"
            )

        except Exception as e:

            print(
                f"\n[ERROR] {e}"
            )


if __name__ == "__main__":
    main()
