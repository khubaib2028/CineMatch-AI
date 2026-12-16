
import sqlite3

from pathlib import Path
from contextlib import contextmanager


# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "cinematch.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

@contextmanager
def get_connection():

    # Create database folder automatically
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

def init_db():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS movie_collection (

                movie_id INTEGER PRIMARY KEY,

                title TEXT NOT NULL,

                genres TEXT,

                year TEXT,

                is_favorite INTEGER NOT NULL DEFAULT 0,

                added_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


# --------------------------------------------------
# ADD MOVIE TO COLLECTION
# --------------------------------------------------

def add_movie(movie_id, title, genres, year):

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT OR IGNORE INTO movie_collection
            (movie_id, title, genres, year)
            VALUES (?, ?, ?, ?)
        """, (movie_id, title, genres, year))

        return cursor.rowcount > 0


# --------------------------------------------------
# GET ALL COLLECTION MOVIES
# --------------------------------------------------

def get_collection():

    with get_connection() as connection:

        cursor = connection.execute("""
            SELECT *
            FROM movie_collection
            ORDER BY added_at DESC, title ASC
        """)

        return [dict(row) for row in cursor.fetchall()]


# --------------------------------------------------
# GET FAVOURITE MOVIES
# --------------------------------------------------

def get_favorites():

    with get_connection() as connection:

        cursor = connection.execute("""
            SELECT *
            FROM movie_collection
            WHERE is_favorite = 1
            ORDER BY added_at DESC, title ASC
        """)

        return [dict(row) for row in cursor.fetchall()]


# --------------------------------------------------
# CHECK IF MOVIE EXISTS IN COLLECTION
# --------------------------------------------------

def get_movie(movie_id):

    with get_connection() as connection:

        cursor = connection.execute("""
            SELECT *
            FROM movie_collection
            WHERE movie_id = ?
        """, (movie_id,))

        result = cursor.fetchone()

        return dict(result) if result else None


# --------------------------------------------------
# UPDATE FAVOURITE STATUS
# --------------------------------------------------

def set_favorite(movie_id, is_favorite=True):

    favorite_value = 1 if is_favorite else 0

    with get_connection() as connection:

        cursor = connection.execute("""
            UPDATE movie_collection
            SET is_favorite = ?
            WHERE movie_id = ?
        """, (favorite_value, movie_id))

        return cursor.rowcount > 0


# --------------------------------------------------
# REMOVE MOVIE FROM COLLECTION
# --------------------------------------------------

def remove_movie(movie_id):

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM movie_collection
            WHERE movie_id = ?
        """, (movie_id,))

        return cursor.rowcount > 0


# --------------------------------------------------
# INITIALIZE DATABASE ON IMPORT
# --------------------------------------------------

init_db()
