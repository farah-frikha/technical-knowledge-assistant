import os

from dotenv import load_dotenv
from groq import (
    Groq,
    RateLimitError,
    AuthenticationError,
    APIConnectionError,
    APIStatusError
)

load_dotenv()
class GroqClientError(Exception):
    """Raised when the Groq API request fails."""

class GroqClient:

    def __init__(self, model: str):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY is not configured")

        self.client = Groq(api_key=api_key)
        self.model = model

    
    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2
            )

            content = response.choices[0].message.content

            if not content:
                raise GroqClientError("Groq returned an empty response")

            return content

        except RateLimitError as error:
            raise GroqClientError(
                "Groq rate limit exceeded. Please try again later."
            ) from error

        except AuthenticationError as error:
            raise GroqClientError(
                "Groq authentication failed. Check your API key."
            ) from error

        except APIConnectionError as error:
            raise GroqClientError(
                "Unable to connect to the Groq API."
            ) from error

        except APIStatusError as error:
            raise GroqClientError(
                f"Groq API returned HTTP {error.status_code}."
            ) from error

        except GroqClientError:
            raise

        except Exception as error:
            raise GroqClientError(
                f"Unexpected error while calling Groq: {error}"
            ) from error
