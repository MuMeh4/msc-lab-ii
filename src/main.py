import data

def main():
    # Load the HU-News dataset
    hu_dataset = data.load_hu_news_dataset()

    if hu_dataset is not None:
        print("HU-News dataset loaded successfully.")
        print(hu_dataset)
    else:
        print("Failed to load the HU-News dataset.")

if __name__ == "__main__":
    main()