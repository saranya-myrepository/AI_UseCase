import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"


class HuggingFaceChatModel:

    def __init__(self):

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def invoke(self, messages):

        user_query = ""
        system_prompt = ""

        for m in messages:
            name = m.__class__.__name__

            if name == "HumanMessage":
                user_query = m.content

            if name == "SystemMessage":
                system_prompt = m.content

        prompt = f"""
{system_prompt}

Question:
{user_query}

Answer based only on the provided context.
"""

        inputs = self.tokenizer(prompt, return_tensors="pt")

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.3
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return type("obj", (), {"content": response})


def get_chat_model():
    return HuggingFaceChatModel()