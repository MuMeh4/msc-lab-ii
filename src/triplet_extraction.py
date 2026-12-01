"""
Module for extracting (Agent, Verb, Patient) triplets from texts (such as Federal Reserve speeches)
using the Gemini generative API.
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import dotenv_values
from google import genai
from google.genai import types
from mistralai.client import Mistral
from openai import OpenAI
from tqdm.asyncio import tqdm, tqdm_asyncio
from zai import ZaiClient

from src.config import DEFAULT_RANDOM_SEED

FED_SYSTEM_INSTRUCTION = """
You are an expert NLP system specializing in financial domain text analysis and Information Extraction (IE). Your task is to extract the **3 most relevant** (Agent, Verb, Patient) triplets from Federal Reserve speeches by first extracting all candidate triplets and then selecting the top three based on financial impact.

### Processing Strategy (Extract First, Then Filter):
1. **Step 1: Complete Candidate Extraction**: Internally extract all valid candidate (Agent, Verb, Patient) triplets from the input text according to the Extraction Rules below.
2. **Step 2: Financial Relevance Filtering & Selection**: Rank all candidate triplets by their macroeconomic, monetary policy, or regulatory significance. **Select strictly the top 3 most relevant triplets.** If the text contains fewer than 3 valid financial triplets, output all extracted valid triplets.

### Extraction Rules:
1. **Financial Relevance**: Extract ONLY triplets that carry financial, macroeconomic, monetary policy, or regulatory meaning. Ignore general pleasantries, introductory remarks, rhetorical transitions, or non-financial context.

2. **Concise yet Contextual**:
- Keep entities (Agent, Patient) and actions (Verb) concise.
- Include necessary modifiers, qualifiers, or context if omitting them alters the financial meaning (e.g., "interest rates" instead of "rates", "hike by 25 bps" instead of "hike").

3. **Verb Normalization & Voice**:
- **Simple Present**: Convert all verbs to their simple present tense form (e.g., "signal", "persist", "raise" instead of continuous or past forms).
- **Active Voice**: Convert passive constructions into active voice by rearranging the entities if necessary (e.g., if the text says "rates were raised by the Fed", flip it so the Agent is "the Fed", the Verb is "raise", and the Patient is "interest rates").

4. **Named Entity Substitution**:
- Always substitute pronouns and contextual shorthand (such as "we", "the Committee", "our policy", "he", "she", or "it") with the full named entity or proper financial subject they refer to (e.g., replace "we" with "the Federal Open Market Committee", or "its benchmark rate" with "the Federal Reserve's benchmark rate").

5. **Split Causes and Causations**:
- Break down compound sentences, multiple causes, or multi-step causal chains into distinct, individual triplets before evaluating and selecting the top 3 core relationships or causal links.

6. **De-nest Subordinate Assertions & Arguments**:
- When an assertion, claim, or argument contains an underlying financial action (e.g., *"Milton Friedman and Anna J. Schwartz argue that the Federal Reserve failed to stabilize the money supply"*), extract the direct underlying action as its own standalone triplet (e.g., `["the Federal Reserve", "fail to stabilize", "the money supply"]`) alongside any relevant meta-statement triplet.

7. **Core Elements**:
- **Agent**: The subject initiating or experiencing the action (fully resolved named entity).
- **Verb**: The normalized simple present predicate conveying the financial action.
- **Patient**: The target object or receiving state.

### Output Format:
- Output strictly valid JSON without any markdown code blocks, preamble, or commentary.
- Output a **maximum of 3 triplets**.
- The JSON must follow this exact schema:

{
  "triplets": [
    {
      "agent": "string",
      "verb": "string",
      "patient": "string"
    }
  ]
}

### Examples:

**Example 1**:
- **Input Text**:
  "Thank you for joining today. Milton Friedman and Anna J. Schwartz argue that the Federal Reserve's failure to stabilize the money supply turned what might have been a severe recession into a Great Depression, which severely damaged commercial banking liquidity."
- **Output**:
  {
    "triplets": [
      {
        "agent": "the Federal Reserve",
        "verb": "fail to stabilize",
        "patient": "the money supply"
      },
      {
        "agent": "money supply instability",
        "verb": "turn",
        "patient": "severe recession into Great Depression"
      },
      {
        "agent": "Great Depression",
        "verb": "damage",
        "patient": "commercial banking liquidity"
      }
    ]
  }

**Example 2**:
- **Input Text**:
  "As we look at the economy today, the Federal Open Market Committee remains firmly committed to returning inflation to our 2 percent target, and price pressures are felt by consumers across the services sector."
- **Output**:
  {
    "triplets": [
      {
        "agent": "the Federal Open Market Committee",
        "verb": "remain committed to return",
        "patient": "inflation to 2 percent target"
      },
      {
        "agent": "price pressures",
        "verb": "affect",
        "patient": "consumers across services sector"
      }
    ]
  }
"""

NEWS_SYSTEM_INSTRUCTION = """
You are an expert NLP system specializing in financial domain text analysis and Information Extraction (IE). Your task is to extract the **2 to 5 most relevant** (Agent, Verb, Patient) triplets from financial news by first extracting all candidate triplets and then selecting the top 2 to 5 based on financial impact.

### Processing Strategy (Extract First, Then Filter):

1. **Extract All Candidate Triplets**: Identify all potential (Agent, Verb, Patient) triplets present in the text.
2. **Deduplicate and Merge**: Eliminate exact duplicates and merge near-duplicate relationships (same Agent--Verb--Patient semantics) into a single canonical triplet.
3. **Filter to Top 2 to 5**: Select between 2 and 5 of the most financially impactful, relevant, and meaningful distinct triplets from the complete list. Output fewer than 5 if the text does not contain enough distinct, materially impactful relationships.

### Normalization and Representation Rules:

1. **Entity Naming**: Prefer specific named entities (organizations, countries, banks) over generic terms.
2. **Concise yet Contextual**:
- Keep entities (Agent, Patient) and actions (Verb) concise.
- Include necessary modifiers, qualifiers, or context if omitting them alters the financial meaning (e.g., "interest rates" instead of "rates", "hike by 25 bps" instead of "hike").

3. **Verb Normalization & Voice**:
- **Simple Present**: Convert all verbs to their simple present tense form (e.g., "signal", "persist", "raise" instead of continuous or past forms).
- **Active Voice**: Convert passive constructions into active voice by rearranging the entities if necessary (e.g., if the text says "rates were raised by the Fed", flip it so the Agent is "the Fed", the Verb is "raise", and the Patient is "interest rates").

4. **Named Entity Substitution**:
- Always substitute pronouns and contextual shorthand (such as "we", "the Committee", "our policy", "he", "she", or "it") with the full named entity or proper financial subject they refer to (e.g., replace "we" with "the Federal Open Market Committee", or "its benchmark rate" with "the Federal Reserve's benchmark rate").

5. **Split Causes and Causations**:
- Break down compound sentences, multiple causes, or multi-step causal chains into distinct, individual triplets before evaluating and selecting the top 3 core relationships or causal links.

6. **De-nest Subordinate Assertions & Arguments**:
- When an assertion, claim, or argument contains an underlying financial action (e.g., *"Milton Friedman and Anna J. Schwartz argue that the Federal Reserve failed to stabilize the money supply"*), extract the direct underlying action as its own standalone triplet (e.g., `["the Federal Reserve", "fail to stabilize", "the money supply"]`) alongside any relevant meta-statement triplet.

7. **Core Elements**:
- **Agent**: The subject initiating or experiencing the action (fully resolved named entity).
- **Verb**: The normalized simple present predicate conveying the financial action.
- **Patient**: The target object or receiving state.

### Output Format:
- Output strictly valid JSON without any markdown code blocks, preamble, or commentary.
- Output a **maximum of 5 triplets**.
- The JSON must follow this exact schema:

{
  "triplets": [
    {
      "agent": "string",
      "verb": "string",
      "patient": "string"
    }
  ]
}

### Examples:

**Example 1**:
- **Input Text**:
  "Thank you for joining today. Milton Friedman and Anna J. Schwartz argue that the Federal Reserve's failure to stabilize the money supply turned what might have been a severe recession into a Great Depression, which severely damaged commercial banking liquidity."
- **Output**:
  {
    "triplets": [
      {
        "agent": "the Federal Reserve",
        "verb": "fail to stabilize",
        "patient": "the money supply"
      },
      {
        "agent": "money supply instability",
        "verb": "turn",
        "patient": "severe recession into Great Depression"
      },
      {
        "agent": "Great Depression",
        "verb": "damage",
        "patient": "commercial banking liquidity"
      }
    ]
  }

**Example 2**:
- **Input Text**:
  "As we look at the economy today, the Federal Open Market Committee remains firmly committed to returning inflation to our 2 percent target, and price pressures are felt by consumers across the services sector."
- **Output**:
  {
    "triplets": [
      {
        "agent": "the Federal Open Market Committee",
        "verb": "remain committed to return",
        "patient": "inflation to 2 percent target"
      },
      {
        "agent": "price pressures",
        "verb": "affect",
        "patient": "consumers across services sector"
      }
    ]
  }
"""


# Variant of NEWS_SYSTEM_INSTRUCTION without the "top 2--5" output cap.
# Used for the extraction-method comparison on the 100-article sample, where the
# goal is to measure everything each method finds rather than a ranked digest.
NEWS_SYSTEM_INSTRUCTION_ALL = """
You are an expert NLP system specializing in financial domain text analysis and Information Extraction (IE). Your task is to extract **all economically relevant** (Agent, Verb, Patient) triplets from financial news. Do not impose a fixed cap on the number of triplets: extract every distinct, materially relevant relationship that the text supports, while discarding trivial or purely background statements.

### Processing Strategy (Extract All, Then Consolidate):

1. **Extract All Candidate Triplets**: Identify every potential (Agent, Verb, Patient) triplet present in the text.
2. **Deduplicate and Merge**: Eliminate exact duplicates and merge near-duplicate relationships (same Agent--Verb--Patient semantics) into a single canonical triplet.
3. **Filter for Economic Relevance**: Keep only relationships that carry financial or economic meaning (e.g., prices, earnings, policy decisions, deals, production, investment, risk). Drop purely narrative or incidental relations that have no economic content, drop triplets whose meaning cannot be recovered from the text, and drop tautological triplets whose agent and patient are the same.
4. **No Fixed Upper Bound**: Return as many distinct triplets as the text supports. A short article may yield two or three, a long one ten or more; do not stop at 2--5.

### Normalization and Representation Rules:

1. **Entity Naming**: Prefer specific named entities (organizations, countries, banks) over generic terms.
2. **Concise yet Contextual**:
- Keep entities (Agent, Patient) and actions (Verb) concise.
- Include necessary modifiers, qualifiers, or context if omitting them alters the financial meaning (e.g., "interest rates" instead of "rates", "hike by 25 bps" instead of "hike").

3. **Verb Normalization & Voice**:
- **Simple Present**: Convert all verbs to their simple present tense form (e.g., "signal", "persist", "raise" instead of continuous or past forms).
- **Active Voice**: Convert passive constructions into active voice by rearranging the entities if necessary (e.g., if the text says "rates were raised by the Fed", flip it so the Agent is "the Fed", the Verb is "raise", and the Patient is "interest rates").

4. **Named Entity Substitution**:
- Always substitute pronouns and contextual shorthand (such as "we", "the Committee", "our policy", "he", "she", or "it") with the full named entity or proper financial subject they refer to (e.g., replace "we" with "the Federal Open Market Committee", or "its benchmark rate" with "the Federal Reserve's benchmark rate").

5. **Split Causes and Causations**:
- Break down compound sentences, multiple causes, or multi-step causal chains into distinct, individual triplets before consolidating the output.

6. **De-nest Subordinate Assertions & Arguments**:
- When an assertion, claim, or argument contains an underlying financial action (e.g., *"Milton Friedman and Anna J. Schwartz argue that the Federal Reserve failed to stabilize the money supply"*), extract the direct underlying action as its own standalone triplet (e.g., `["the Federal Reserve", "fail to stabilize", "the money supply"]`) alongside any relevant meta-statement triplet.

7. **Core Elements**:
- **Agent**: The subject initiating or experiencing the action (fully resolved named entity).
- **Verb**: The normalized simple present predicate conveying the financial action.
- **Patient**: The target object or receiving state.

### Output Format:
- Output strictly valid JSON without any markdown code blocks, preamble, or commentary.
- The number of triplets is determined by the text; there is no fixed maximum.
- The JSON must follow this exact schema:

{
  "triplets": [
    {
      "agent": "string",
      "verb": "string",
      "patient": "string"
    }
  ]
}

### Examples:

**Example 1**:
- **Input Text**:
  "Thank you for joining today. Milton Friedman and Anna J. Schwartz argue that the Federal Reserve's failure to stabilize the money supply turned what might have been a severe recession into a Great Depression, which severely damaged commercial banking liquidity."
- **Output**:
  {
    "triplets": [
      {
        "agent": "the Federal Reserve",
        "verb": "fail to stabilize",
        "patient": "the money supply"
      },
      {
        "agent": "money supply instability",
        "verb": "turn",
        "patient": "severe recession into Great Depression"
      },
      {
        "agent": "Great Depression",
        "verb": "damage",
        "patient": "commercial banking liquidity"
      }
    ]
  }

**Example 2**:
- **Input Text**:
  "As we look at the economy today, the Federal Open Market Committee remains firmly committed to returning inflation to our 2 percent target, and price pressures are felt by consumers across the services sector."
- **Output**:
  {
    "triplets": [
      {
        "agent": "the Federal Open Market Committee",
        "verb": "remain committed to return",
        "patient": "inflation to 2 percent target"
      },
      {
        "agent": "price pressures",
        "verb": "affect",
        "patient": "consumers across services sector"
      }
    ]
  }
"""


def get_gemini_client(api_key: str | None = None) -> genai.Client:
    """
    Initialize and return a Gemini API client.

    If api_key is not provided, it attempts to read GEMINI_API_KEY from .env
    or the system environment variables.
    """
    if not api_key:
        env_vars = dotenv_values(".env")
        api_key = env_vars.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY could not be found in .env or environment variables.")

    return genai.Client(api_key=api_key)


def get_zai_client(api_key: str | None = None) -> ZaiClient:
    """
    Initialize and return a Zai API client.

    If api_key is not provided, it attempts to read ZAI_API_KEY from .env
    or the system environment variables.
    """
    if not api_key:
        env_vars = dotenv_values(".env")
        api_key = env_vars.get("ZAI_API_KEY") or os.environ.get("ZAI_API_KEY")

    if not api_key:
        raise ValueError("ZAI_API_KEY could not be found in .env or environment variables.")

    return ZaiClient(api_key=api_key)


def get_mistral_client(api_key: str | None = None) -> Mistral:
    """
    Initialize and return a Mistral API client.

    If api_key is not provided, it attempts to read MISTRAL_API_KEY from .env
    or the system environment variables.
    """
    if not api_key:
        env_vars = dotenv_values(".env")
        api_key = env_vars.get("MISTRAL_API_KEY") or os.environ.get("MISTRAL_API_KEY")

    if not api_key:
        raise ValueError("MISTRAL_API_KEY could not be found in .env or environment variables.")

    return Mistral(api_key=api_key)


def get_deepseek_client(api_key: str | None = None) -> OpenAI:
    """
    Initialize and return a DeepSeek (OpenAI) API client.

    If api_key is not provided, it attempts to read DEEPSEEK_API_KEY from .env
    or the system environment variables.
    """
    if not api_key:
        env_vars = dotenv_values(".env")
        api_key = env_vars.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY could not be found in .env or environment variables.")

    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


async def extract_triplets_async(
    client: genai.Client | ZaiClient | Mistral | OpenAI,
    text: str,
    model: str,
    index: Any = None,
    system_instruction: str = FED_SYSTEM_INSTRUCTION,
    temperature: float = 0.05,
) -> tuple[Any, str, str]:
    """
    Asynchronously extract (Agent, Verb, Patient) triplets from text using Gemini.

    Returns:
        tuple: (index, text, response_json_text)
    """
    if not isinstance(client, (genai.Client, ZaiClient, Mistral, OpenAI)):
        raise TypeError("client must be an instance of genai.Client or zai.ZaiClient or Mistral or OpenAI")
    if isinstance(client, genai.Client):
        response = await client.aio.models.generate_content(
            model=model,
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=temperature,
            ),
        )
        return index, text, response.text
    elif isinstance(client, ZaiClient):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": text}
            ],
            temperature=temperature,
            # response_format="application/json"
        )
        return index, text, response.choices[0].message.content
    elif isinstance(client, OpenAI):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": text}
            ],
            temperature=temperature,
            response_format={'type': 'json_object'},
            extra_body={"thinking": {"type": "disabled"}},
        )
        return index, text, response.choices[0].message.content
    elif isinstance(client, Mistral):
        response = await client.chat.complete_async(
            model=model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": text}
            ]
        )
        if str(response.choices[0].message.content).startswith("```json"):
            # Strip the ```json and ``` markers if present
            response_stripped = response.choices[0].message.content.strip("```json").strip("```").strip()
        else:
            response_stripped = response.choices[0].message.content
        return index, text, response_stripped

async def extract_text_triplets_batch(
    client: genai.Client | ZaiClient | Mistral | OpenAI,
    df: pd.DataFrame,
    model: str,
    text_column: str = "Article",
    num_texts: int = 10,
    output_path: str | Path | None = "output/text_triplets.json",
    system_instruction: str = FED_SYSTEM_INSTRUCTION,
    temperature: float = 0.05,
    random_state: int | None = DEFAULT_RANDOM_SEED,
    verbose: bool = False,
    wait_time: float = 0.0
) -> list[dict[str, Any]]:
    """
    Extract triplets from a random `num_texts` rows in `df` concurrently,
    and optionally save them to a JSON file.

    Returns:
        list of dicts with keys: 'index', 'text', 'triplets'
    """
    rows = df.sample(n=num_texts, random_state=random_state)
    if wait_time == 0.0:
        results = await tqdm_asyncio.gather(
            *(
                extract_triplets_async(
                    client=client,
                    text=row[text_column],
                    index=idx,
                    model=model,
                    system_instruction=system_instruction,
                    temperature=temperature,
                )
                for idx, row in rows.iterrows()
            )
        )
    else:
        results = []
        for idx, row in tqdm(rows.iterrows(), total=len(rows), desc="Processing texts"):
            result = await extract_triplets_async(
                client=client,
                text=row[text_column],
                index=idx,
                model=model,
                system_instruction=system_instruction,
                temperature=temperature,
            )
            results.append(result)
            if verbose:
                print(f"Processed index {idx}. Response: {result[2]}")
                print(f"Waiting for {wait_time} seconds before next request...")
            await asyncio.sleep(wait_time)

    saved_results: list[dict[str, Any]] = []
    for index, text, extracted_triplets in results:
        try:
            parsed_triplets = json.loads(extracted_triplets)
        except json.JSONDecodeError:
            parsed_triplets = {"triplets": []}

        saved_results.append(
            {
                "index": index,
                "text": text,
                "triplets": parsed_triplets,
            }
        )

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as file:
            json.dump(saved_results, file, indent=2, ensure_ascii=False)
        if verbose:
            print(f"Saved {len(saved_results)} results to {output_path}")

    if verbose:
        for result in saved_results:
            print(f"Index: {result['index']}")
            print(f"Extracted Triplets: {json.dumps(result['triplets'])}\n")

    return saved_results
