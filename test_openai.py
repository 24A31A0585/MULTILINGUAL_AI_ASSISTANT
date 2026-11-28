
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, RateLimitError, APIConnectionError

# Load .env from the main project folder
project_folder = Path(__file__).resolve().parent
load_dotenv(project_folder / ".env")

api_key = os.getenv("OPENAI_API_KEY")
model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

if not api_key:
    print("ERROR: OPENAI_API_KEY was not found.")
    print("Please check your .env file.")
    raise SystemExit(1)

try:
    client = OpenAI(api_key=api_key)

    print("Connecting to OpenAI...")

    response = client.responses.create(
        model=model,
        input="Explain artificial intelligence in simple English in three sentences."
    )

    print("\nOpenAI connection successful!")
    print("\nAI response:")
    print(response.output_text)

except AuthenticationError:
    print("ERROR: API key is invalid. Check your .env file.")

except RateLimitError:
    print("ERROR: API quota or billing limit reached.")
    print("Please check your OpenAI API billing.")

except APIConnectionError:
    print("ERROR: Could not connect to OpenAI.")
    print("Please check your internet connection.")

except Exception as error:
    print("An error occurred:")
    print(type(error).__name__, str(error))
