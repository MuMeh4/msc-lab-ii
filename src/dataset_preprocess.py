import pandas as pd
from datasets import DatasetDict

def preprocess_reuters_financial_news_dataset(dataset: "DatasetDict") -> "pd.DataFrame":
    """
    Preprocess the Reuters Financial News dataset.

    Args:
        dataset (Dataset | DatasetDict): The input dataset.

    Returns:
        pd.DataFrame: The preprocessed dataframe.
    """
    df = pd.DataFrame(dataset)
    df["Date"] = df["Date"].str.replace(
        r" (EST|EDT)$",
        lambda match: {"EST": " -0500", "EDT": " -0400"}[match.group(1)],
        regex=True,
    )

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="mixed",
        errors="coerce",
        utc=True,
    )

    return df

def preprocess_federal_reserve_speeches_dataset(dataset: "DatasetDict", date_from: "pd.Timestamp", date_to: "pd.Timestamp") -> "pd.DataFrame":
    fed_df = pd.DataFrame(dataset)
    fed_df = fed_df[fed_df["country"] == "United States"]
    fed_df["date"] = pd.to_datetime(fed_df["date"], utc=True)
    fed_df = fed_df[(fed_df["date"] >= date_from) & (fed_df["date"] <= date_to)]
    
    for index, row in fed_df.iterrows():
        if "* * *" in row["text"]:
            fed_df.at[index, "text"] = row["text"].split("* * *", 1)[1]
        elif "*      *      *" in row["text"]:
            fed_df.at[index, "text"] = row["text"].split("*      *      *", 1)[1]
        else:
            print(f"Warning: No truncation pattern found in speech text at index {index}. Text will not be truncated.")

    return fed_df