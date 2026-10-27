from datetime import datetime
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from dotenv import dotenv_values
import pandas as pd

config = dotenv_values(".env")

def _load_arrow_cache(dataset_path: str) -> DatasetDict:
    """Load a cache whose embedded feature metadata is incompatible with datasets."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    from datasets import DatasetInfo, Features, Sequence, Value

    arrow_path = os.path.join(dataset_path, "train", "data-00000-of-00001.arrow")
    table = ipc.open_stream(pa.memory_map(arrow_path, "r")).read_all()
    table = table.replace_schema_metadata(None)
    features = Features({
        "Headline": Value("string"),
        "Journalists": Sequence(Value("string")),
        "Date": Value("string"),
        "Link": Value("string"),
        "Summary": Value("string"),
        "Article": Value("string"),
        "__index_level_0__": Value("int64"),
    })
    return DatasetDict({
        "train": Dataset(table, info=DatasetInfo(features=features)),
    })

def my_load_dataset(dataset_name: str, filter_func=None) -> "Dataset | DatasetDict":
    """
    Load a custom dataset from Hugging Face or from a local parquet files if available.

    Returns:
        DatasetDict: The loaded dataset.
    """
    # Check if the dataset is already in the parquet format in the local folder
    dataset_path = dataset_name.replace("/", "_")
    try:
        if os.path.exists(f"data/{dataset_path}") and os.listdir(f"data/{dataset_path}"):
            print("Loading custom dataset from local cache...")
            cache_path = f"data/{dataset_path}"
            try:
                my_dataset = load_from_disk(cache_path)
            except TypeError as error:
                if "dataclass type or instance" not in str(error):
                    raise
                my_dataset = _load_arrow_cache(cache_path)
        else:
            print("Loading custom dataset from Hugging Face...")
            my_dataset = load_dataset(f"{dataset_name}", token=config.get("HF_TOKEN"))
            # Save the dataset to the local folder in parquet format for future use
            if filter_func:
                my_dataset = my_dataset.filter(filter_func)
            my_dataset.save_to_disk(f"data/{dataset_path}")
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        raise e

    return my_dataset

def load_hu_news_dataset() -> "Dataset | DatasetDict":
    """
    Load the HU-News dataset from Hugging Face or from a local parquet files if available.

    Returns:
        DatasetDict: The loaded HU-News dataset.
    """
    return my_load_dataset("batubayk/HU-News")

def load_hunsum_2_abstractive_dataset() -> "Dataset | DatasetDict":
    """
    Load the HUNSUM 2 Abstractive dataset from Hugging Face or from a local parquet files if available.

    Returns:
        DatasetDict: The loaded HUNSUM 2 Abstractive dataset.
    """
    return my_load_dataset("SZTAKI-HLT/HunSum-2-abstractive", filter_func=lambda x: x["date_of_creation"] and x["date_of_creation"] >= datetime(2019, 1, 1) and x["date_of_creation"] < datetime(2023, 1, 1))

def load_bloomberg_financial_news_dataset() -> "Dataset | DatasetDict":
    """
    Load the Bloomberg Financial News dataset from Hugging Face or from a local parquet files if available.

    Returns:
        DatasetDict: The loaded Bloomberg Financial News dataset.
    """
    return my_load_dataset("genloop/bloomberg_financial_news_120k")

def load_reuters_financial_news_dataset() -> "Dataset | DatasetDict":
    """
    Load the Reuters Financial News dataset from Hugging Face or from a local parquet files if available.

    Returns:
        DatasetDict: The loaded Reuters Financial News dataset.
    """
    return my_load_dataset("danidanou/Reuters_Financial_News")

def load_federal_reserve_speeches_dataset() -> "Dataset | DatasetDict":
    """
    Load the Federal Reserve Speeches dataset from Hugging Face or from a local parquet files if available.

    Returns:
        DatasetDict: The loaded Federal Reserve Speeches dataset.
    """
    return my_load_dataset("angelo1998/ECB-FED-speeches")

def load_all_preprocessed_data(
    date_from: Optional[pd.Timestamp] = None,
    date_to: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and preprocess both the Reuters financial news and Federal Reserve speeches datasets.
    If date_from and date_to are not provided, Fed speeches are aligned to the date span
    of the preprocessed news dataset.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (news_df, fed_df)
    """
    from src.dataset_preprocess import (
        preprocess_federal_reserve_speeches_dataset,
        preprocess_reuters_financial_news_dataset,
    )

    news_dataset = load_reuters_financial_news_dataset()
    news_df = preprocess_reuters_financial_news_dataset(news_dataset["train"])

    start_date = date_from if date_from is not None else news_df["Date"].min()
    end_date = date_to if date_to is not None else news_df["Date"].max()

    fed_dataset = load_federal_reserve_speeches_dataset()
    fed_df = preprocess_federal_reserve_speeches_dataset(fed_dataset["train"], start_date, end_date)

    return news_df, fed_df

def load_saved_triplets(file_path: Union[str, Path] = "output/fed_speech_triplets.json") -> List[Dict[str, str]]:
    """
    Load unique extracted (Agent, Verb, Patient) triplets from a JSON output file.

    Args:
        file_path (str | Path): Path to the saved triplets JSON file.

    Returns:
        list of dict: List of unique triplet dicts.
    """
    path = Path(file_path)
    if not path.exists():
        print(f"Warning: File not found: {file_path}")
        return []

    with open(path, "r", encoding="utf-8") as file:
        speech_records = json.load(file)

    saved_triplets: List[Dict[str, str]] = []
    for record in speech_records:
        triplet_data = record.get("triplets", {})
        if isinstance(triplet_data, dict):
            triplets_list = triplet_data.get("triplets", [])
        elif isinstance(triplet_data, list):
            triplets_list = triplet_data
        else:
            triplets_list = []

        for item in triplets_list:
            if isinstance(item, dict) and item not in saved_triplets:
                saved_triplets.append(item)

    return saved_triplets