"""Download the MovieLens Latest Small files required by CineMatch AI."""

from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_URL = (
    "https://files.grouplens.org/datasets/"
    "movielens/ml-latest-small.zip"
)
REQUIRED_FILES = ("movies.csv", "ratings.csv")


def ensure_movielens_data() -> None:
    """Ensure the MovieLens CSV files needed by the app are available locally.

    Existing non-empty files are preserved. Only missing or empty required
    files are downloaded from the official GroupLens dataset archive.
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
    request = Request(
        DATASET_URL,
        headers={"User-Agent": "CineMatch-AI/1.0"},
    )

    try:
        with urlopen(request, timeout=90) as response:
            archive_bytes = response.read()

        with ZipFile(BytesIO(archive_bytes)) as archive:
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

    except (OSError, BadZipFile, RuntimeError) as error:
        raise RuntimeError(
            "Unable to prepare the MovieLens dataset. Check your internet "
            "connection and try again."
        ) from error
