import os
from groq import Groq

# Replace with your actual Groq API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    print("Error: GROQ_API_KEY not set in environment variables.")
else:
    client = Groq(api_key=GROQ_API_KEY)
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": "Tell me a joke.",
                }
            ],
            model="llama3-70b-8192",
        )
        print("Successfully received a response from Groq:")
        print(chat_completion.choices[0].message.content)
    except Exception as e:
        print(f"Failed to get a response from Groq. Error: {e}")