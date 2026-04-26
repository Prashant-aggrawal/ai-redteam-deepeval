import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

def my_llm(prompt):
    response = client.chat.completions.create(
        model="gpt-5-nano",   # 👈 cheapest model
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content