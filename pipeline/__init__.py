"""
The `pipeline` package holds the building blocks of the offline data lane.

    data_source.py  -> reads the huge JSONL files from Hugging Face line by line
    products.py     -> turns raw product listings into the sampled product table
    reviews.py      -> collects and cleans the reviews of the sampled products

None of these files run anything on their own. `build_dataset.py` (in the
project root) imports them and calls their functions in the right order.
"""
