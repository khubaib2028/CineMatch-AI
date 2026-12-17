"""Download the MovieLens Latest Small files required by CineMatch AI."""

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import certifi
import requests


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_URL = (
    "https://files.grouplens.org/datasets/"
    "movielens/ml-latest-small.zip"
)
# Keep the full set available for both the app and the repository's tests.
REQUIRED_FILES = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")


def ensure_movielens_data() -> None:
    """Ensure required MovieLens CSV files exist, downloading missing files.

    Existing non-empty files are preserved. TLS certificate verification stays
    enabled and uses certifi's maintained CA bundle.
    """
    missing = [
        filename
        for filename in REQUIRED_FILES
        if not (DATA_DIR / filename).is_file()
        or (DATA_DIR / filename).stat().st_size == 0
    ]

    if not missing:
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        response = requests.get(
            DATASET_URL,
            headers={"User-Agent": "CineMatch-AI/1.0"},
            timeout=(10, 90),
            verify=certifi.where(),
        )
        response.raise_for_status()

        with ZipFile(BytesIO(response.content)) as archive:
            archive_names = archive.namelist()

            for filename in missing:
                member = next(
                    (
                        name
                        for name in archive_names
                        if name.endswith(f"/{filename}")
                    ),
                    None,
                )
                if member is None:
                    raise RuntimeError(
                        f"{filename} was not found in the MovieLens archive."
                    )

                temporary_path = DATA_DIR / f".{filename}.tmp"
                temporary_path.write_bytes(archive.read(member))
                temporary_path.replace(DATA_DIR / filename)

    except (requests.RequestException, BadZipFile, OSError, RuntimeError) as error:
        raise RuntimeError(
            "Unable to prepare the MovieLens dataset. Check the network "
            "connection and TLS certificate configuration, then try again."
        ) from error
