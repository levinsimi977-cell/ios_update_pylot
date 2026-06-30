import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)


def generate_dynamic_prompt(goal: str) -> str:
    """
    Generates an optimized technical prompt based on a raw user goal.
    Automatically uses OPENAI_API_KEY from the environment.
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0.5)

    meta_prompt_template = PromptTemplate.from_template(
        """User goal: {goal}

You are an expert technical prompt engineer. Your task is to convert the user's goal into a single, concise, and direct instructional prompt for an AI coding assistant.
The prompt should be highly technical, straight to the point, and written in English.
Return ONLY the generated prompt, without any conversational text or quotes."""
    )

    prompt_generator_chain = meta_prompt_template | llm | StrOutputParser()
    return prompt_generator_chain.invoke({"goal": goal})
