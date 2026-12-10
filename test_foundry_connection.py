"""Confirm connectivity to an Azure AI Foundry chat model."""

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def first_value(*names: str) -> str:
    """Return the first configured, non-empty environment variable."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return ""


def test_foundry_project() -> str:
    from openai import OpenAI

    endpoint = first_value("AZURE_AI_INFERENCE_ENDPOINT", "FOUNDRY_ENDPOINT")
    api_key = first_value("AZURE_AI_INFERENCE_API_KEY", "FOUNDRY_API_KEY")
    model = first_value("AZURE_AI_INFERENCE_MODEL", "FOUNDRY_DEPLOYMENT", "MODEL_DEPLOYMENT")

    if not api_key:
        raise RuntimeError("Set AZURE_AI_INFERENCE_API_KEY or FOUNDRY_API_KEY.")

    base_url = endpoint.rstrip("/")
    if "/api/projects/" in base_url:
        base_url = f"{base_url}/openai/v1"
    elif "/openai/v1" not in base_url:
        base_url = f"{base_url}/openai/v1"

    client = OpenAI(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=model or "gpt-5-mini",
        messages=[
            {"role": "system", "content": "Reply briefly and exactly."},
            {"role": "user", "content": "Reply with: Foundry connection successful"},
        ],
    )
    return response.choices[0].message.content.strip()


def test_azure_inference() -> str:
    from azure.ai.inference import ChatCompletionsClient
    from azure.core.credentials import AzureKeyCredential

    endpoint = first_value("AZURE_AI_INFERENCE_ENDPOINT", "FOUNDRY_ENDPOINT")
    api_key = first_value("AZURE_AI_INFERENCE_API_KEY", "FOUNDRY_API_KEY")
    model = first_value("AZURE_AI_INFERENCE_MODEL", "FOUNDRY_DEPLOYMENT", "MODEL_DEPLOYMENT")

    credential = AzureKeyCredential(api_key) if api_key else None
    if credential is None:
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential()

    client = ChatCompletionsClient(endpoint=endpoint, credential=credential)
    kwargs = {
        "messages": [
            {"role": "system", "content": "Reply briefly and exactly."},
            {"role": "user", "content": "Reply with: Foundry connection successful"},
        ]
    }
    if model:
        kwargs["model"] = model

    response = client.complete(**kwargs)
    return response.choices[0].message.content.strip()


def test_azure_openai() -> str:
    from openai import AzureOpenAI

    endpoint = first_value("AZURE_OPENAI_ENDPOINT")
    deployment = first_value("AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_DEPLOYMENT_NAME")
    api_key = first_value("AZURE_OPENAI_API_KEY")
    api_version = first_value("AZURE_OPENAI_API_VERSION", "OPENAI_API_VERSION")

    if not endpoint or not deployment:
        return "missing"

    if not api_key:
        raise RuntimeError("Set AZURE_OPENAI_API_KEY or configure credential-based authentication.")

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version or "2024-10-21",
    )
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": "Reply briefly and exactly."},
            {"role": "user", "content": "Reply with: Foundry connection successful"},
        ],
    )
    return response.choices[0].message.content.strip()


def main() -> int:
    has_project_endpoint = "/api/projects/" in first_value(
        "AZURE_AI_INFERENCE_ENDPOINT", "FOUNDRY_ENDPOINT"
    )
    has_inference_endpoint = bool(first_value("AZURE_AI_INFERENCE_ENDPOINT", "FOUNDRY_ENDPOINT"))
    has_openai_endpoint = bool(first_value("AZURE_OPENAI_ENDPOINT"))

    if not has_inference_endpoint and not has_openai_endpoint:
        print("Configuration missing.")
        print("Set AZURE_AI_INFERENCE_ENDPOINT and AZURE_AI_INFERENCE_API_KEY,")
        print("or set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT, and AZURE_OPENAI_API_KEY.")
        return 1

    try:
        if has_project_endpoint:
            result = test_foundry_project()
        elif has_inference_endpoint:
            result = test_azure_inference()
        else:
            result = test_azure_openai()

        print("Foundry connection successful.")
        print(f"Model response: {result}")
        return 0
    except Exception as exc:
        print(f"Foundry connection failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
