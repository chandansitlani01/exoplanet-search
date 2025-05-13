from openai import OpenAI
import base64
import os
import json

from dotenv import load_dotenv

e = load_dotenv()

client = OpenAI(
            base_url="https://router.requesty.ai/v1",
            api_key=os.getenv("OPENAI_API_KEY"),
        )

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')
    

def call_openai_api(image_path, prompt):
    base64_image = encode_image_to_base64(image_path)

    data_url = f"data:image/jpeg;base64,{base64_image}"

    completion = client.chat.completions.create(
    model="openai/gpt-4.1-mini",
    max_tokens = 200,
    temperature = 0,
    messages=[
        {
        "role": "user",
        "content": [
            {
            "type": "text",
            "text": prompt
            },
            {
            "type": "image_url",
            "image_url": {
                "url": data_url
            }
            }
        ]
        }
    ]
    )
    #print(completion)
    response = completion.choices[0].message.content
    #print(response)
    return response