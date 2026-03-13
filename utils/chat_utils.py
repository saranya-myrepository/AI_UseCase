import os
import sys
import traceback
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


def build_system_prompt(mode: str, context: str, source: str):

    mode_instruction = (
        "Answer in 2-3 sentences."
        if mode == "Concise"
        else "Provide a detailed structured explanation."
    )

    if context:
        return f"""
You are a BFSI assistant specializing in Indian banking regulations and housing finance.

Answer strictly using the provided context.

If the answer is not present in the context, say:
"I don't have information about that in the knowledge base."

Context:
{context}

{mode_instruction}
"""

    return """
You are a BFSI assistant specializing in Indian banking regulations and housing finance.

If you do not know the answer, say:
"I don't have enough information to answer that."
"""


def get_chat_response(chat_model, messages: list, system_prompt: str):

    try:
        langchain_messages = [SystemMessage(content=system_prompt)]

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if not isinstance(content, str):
                continue

            if content.strip() == "":
                continue

            if role == "user":
                langchain_messages.append(HumanMessage(content=content))

            elif role == "assistant":
                langchain_messages.append(AIMessage(content=content))

        human_msgs = [m for m in langchain_messages if isinstance(m, HumanMessage)]

        if not human_msgs:
            return "Please type a question to begin."

        response = chat_model.invoke(langchain_messages)

        if hasattr(response, "content"):
            return response.content

        return str(response)

    except Exception as e:
        print("\nFULL ERROR TRACEBACK\n")
        traceback.print_exc()

        return f"Error getting response from LLM: {str(e)}"