"""
data_source.py - reading the dataset files from Hugging Face.

Why stream instead of download?
    The Electronics product file is about 5 GB and the review file is about
    23 GB. Instead of saving them, we open an internet connection and read
    the file one line at a time. Each line is one product (or one review)
    written as JSON. We look at it, keep it if we need it, and move on.

Who uses this file?
    products.py calls  stream_lines(config.PRODUCTS_URL)
    reviews.py  calls  stream_lines(config.REVIEWS_URL)
"""

import requests


def stream_lines(url, max_lines=None, progress_every=1_000_000):
    """
    Yield the lines of a remote text file one at a time, as strings.

    This is a *generator* (it uses `yield` instead of `return`). The caller
    writes `for line in stream_lines(url): ...` and receives one line per
    loop, while only a small piece of the file is ever held in memory.

    What each argument means:
        url             Web address of the JSONL file.
        max_lines       Stop after this many lines, which is useful for a
                        quick test run. None means read the whole file.
        progress_every  Print a progress message every this many lines, so
                        you can see the script is still working during a
                        long run.
    """
    # stream=True tells requests NOT to download the whole file at once.
    # timeout=60 stops the script if the server goes silent for 60 seconds.
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()  # crash with a clear error on 404/500 etc.

        line_count = 0
        # iter_lines() gives us the file one line at a time (as bytes).
        # chunk_size is how many bytes are fetched per network read;
        # 1 MB is a good balance between speed and memory.
        for raw_line in response.iter_lines(chunk_size=1024 * 1024):
            if not raw_line:          # skip blank lines
                continue

            line_count += 1
            if line_count % progress_every == 0:
                print(f"    ...read {line_count:,} lines")

            yield raw_line.decode("utf-8")

            if max_lines is not None and line_count >= max_lines:
                break

    print(f"    finished reading {line_count:,} lines")
