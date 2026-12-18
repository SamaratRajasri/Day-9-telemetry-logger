
import os
import time
import json
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openai/gpt-4o-mini"
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            "day9_audit.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

# Reduce unnecessary library logs
logging.getLogger("httpx").setLevel(logging.WARNING)

# Function to save telemetry records
def save_telemetry(metrics):
    try:
        with open(
            "day9_telemetry.jsonl",
            "a",
            encoding="utf-8"
        ) as file:
            file.write(json.dumps(metrics) + "\n")

        logging.info("Telemetry record saved successfully.")

    except OSError:
        logging.error("Unable to save telemetry record.")


# Function to execute and monitor LLM API call
def execute_instrumented_llm_call(prompt_text):

    start_time = time.perf_counter()

    logging.info("Initiating LLM request execution...")

    output = None

    try:

        if not API_KEY:
            raise ValueError("OpenRouter API key is missing")

        # Initialize OpenRouter client
        client = OpenAI(
            api_key=API_KEY,
            base_url="https://openrouter.ai/api/v1",
            timeout=30.0,
            max_retries=0
        )

        # Send request to LLM
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=400,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract candidate details. "
                        "Return only valid JSON. "
                        "Do not invent missing details."
                    )
                },
                {
                    "role": "user",
                    "content": prompt_text
                }
            ]
        )

        # Calculate execution time
        latency = round(
            time.perf_counter() - start_time,
            3
        )

        # Extract token usage
        usage = response.usage

        input_tokens = (
            usage.prompt_tokens if usage else None
        )

        output_tokens = (
            usage.completion_tokens if usage else None
        )

        total_tokens = (
            input_tokens + output_tokens
            if input_tokens is not None
            and output_tokens is not None
            else None
        )

        # Extract AI response
        output = response.choices[0].message.content

        if not output:
            raise ValueError("Empty model response")

        # Prepare success telemetry
        telemetry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "model": MODEL,
            "status": "SUCCESS",
            "latency_seconds": latency,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "error": None
        }

        logging.info(
            f"Execution Successful | "
            f"Latency: {latency}s | "
            f"Tokens: {total_tokens}"
        )

    except Exception as e:

        output = None

        latency = round(
            time.perf_counter() - start_time,
            3
        )

        # Prepare failure telemetry
        telemetry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "model": MODEL,
            "status": "FAILED",
            "latency_seconds": latency,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "error": type(e).__name__,
            "http_status": getattr(
                e, "status_code", None
            )
        }

        logging.error(
            f"Execution Failure after {latency}s | "
            f"Error: {type(e).__name__}"
        )

    # Save audit telemetry
    save_telemetry(telemetry)

    return output, telemetry


# Main execution
if __name__ == "__main__":

    sample_prompt = """
    Extract the following candidate details in JSON.

    Name: Rajasri Mudusu
    Email: rajasri@example.com
    Role: Associate Engineer
    """

    output, metrics = execute_instrumented_llm_call(
        sample_prompt
    )

    print("\n--- LLM Extracted Output ---")

    if output:
        print(output)
    else:
        print("No output received.")

    print("\n--- Audit Log Telemetry Data ---")

    print(json.dumps(metrics, indent=4))
