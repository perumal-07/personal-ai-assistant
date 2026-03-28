"""
utils/database.py
MySQL database connection and operations for AutoGen Multi-Agent Assistant.
Tables: users, chat_history, search_cache, weather_cache, email_logs, calendar_logs
"""

import json
from datetime import datetime
from contextlib import contextmanager

import mysql.connector
from mysql.connector import pooling

from config.settings import DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Connection Pool ───────────────────────────────────────────────────────────
_pool = None


def get_pool():
    global _pool
    if _pool is None:
        _pool = pooling.MySQLConnectionPool(
            pool_name="autogen_pool",
            pool_size=5,
            host=DB_HOST,
            port=int(DB_PORT),
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            autocommit=True,
            charset="utf8mb4",
        )
        logger.info("✅ MySQL connection  created successfully.")
    return _pool


@contextmanager
def get_conn():
    conn = get_pool().get_connection()
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Create all tables if they don't exist."""
    with get_conn() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                slack_user_id VARCHAR(50) UNIQUE NOT NULL,
                name VARCHAR(100),
                email VARCHAR(150),
                city VARCHAR(100),
                country VARCHAR(10),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_seen DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            )
        """)
        # Add city and country columns if upgrading existing DB
        try:
            cursor.execute("ALTER TABLE users ADD COLUMN city VARCHAR(100) AFTER email")
        except Exception:
            pass
        try:
            cursor.execute("ALTER TABLE users ADD COLUMN country VARCHAR(10) AFTER city")
        except Exception:
            pass

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                slack_user_id VARCHAR(50),
                channel_id VARCHAR(50),
                thread_ts VARCHAR(50),
                user_message TEXT NOT NULL,
                agent_response TEXT,
                agent_used VARCHAR(50),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_user (slack_user_id),
                INDEX idx_channel (channel_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_cache (
                id INT AUTO_INCREMENT PRIMARY KEY,
                query VARCHAR(500) NOT NULL,
                result TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_query (query(255))
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weather_cache (
                id INT AUTO_INCREMENT PRIMARY KEY,
                city VARCHAR(100) NOT NULL,
                result TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_city (city)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS email_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                slack_user_id VARCHAR(50),
                action VARCHAR(50),
                recipient VARCHAR(150),
                subject VARCHAR(300),
                status VARCHAR(20),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_user (slack_user_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS calendar_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                slack_user_id VARCHAR(50),
                action VARCHAR(50),
                event_title VARCHAR(300),
                event_time DATETIME,
                status VARCHAR(20),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_user (slack_user_id)
            )
        """)

        cursor.close()
        logger.info("✅ All database tables initialized.")


# ── Users ─────────────────────────────────────────────────────────────────────
def upsert_user(slack_user_id: str, name: str = None, email: str = None, city: str = None, country: str = None):
    with get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO users (slack_user_id, name, email, city, country)
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                name = COALESCE(%s, name),
                email = COALESCE(%s, email),
                city = COALESCE(%s, city),
                country = COALESCE(%s, country),
                last_seen = CURRENT_TIMESTAMP
        """, (slack_user_id, name, email, city, country, name, email, city, country))
        cursor.close()


def get_user_location(slack_user_id: str) -> tuple[str | None, str | None]:
    """Returns (city, country) for the user."""
    with get_conn() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT city, country FROM users WHERE slack_user_id = %s",
            (slack_user_id,)
        )
        row = cursor.fetchone()
        cursor.close()
        if row:
            return row.get("city"), row.get("country")
        return None, None


# ── Chat History ──────────────────────────────────────────────────────────────
def save_chat(slack_user_id: str, channel_id: str, thread_ts: str,
              user_message: str, agent_response: str, agent_used: str = None):
    with get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO chat_history
                (slack_user_id, channel_id, thread_ts, user_message, agent_response, agent_used)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (slack_user_id, channel_id, thread_ts, user_message, agent_response, agent_used))
        cursor.close()


def get_chat_history(slack_user_id: str, limit: int = 10) -> list:
    with get_conn() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT user_message, agent_response, agent_used, created_at
            FROM chat_history
            WHERE slack_user_id = %s
            ORDER BY created_at DESC
            LIMIT %s
        """, (slack_user_id, limit))
        rows = cursor.fetchall()
        cursor.close()
        return rows


def get_search_cache(query: str, max_age_minutes: int = 30) -> str | None:
    with get_conn() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT result FROM search_cache
            WHERE query = %s
              AND created_at >= NOW() - INTERVAL %s MINUTE
            ORDER BY created_at DESC LIMIT 1
        """, (query, max_age_minutes))
        row = cursor.fetchone()
        cursor.close()
        return row["result"] if row else None


def save_search_cache(query: str, result: str):
    with get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO search_cache (query, result) VALUES (%s, %s)",
            (query, result)
        )
        cursor.close()



def get_weather_cache(city: str, max_age_minutes: int = 15) -> str | None:
    with get_conn() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT result FROM weather_cache
            WHERE city = %s
              AND created_at >= NOW() - INTERVAL %s MINUTE
            ORDER BY created_at DESC LIMIT 1
        """, (city.lower(), max_age_minutes))
        row = cursor.fetchone()
        cursor.close()
        return row["result"] if row else None


def save_weather_cache(city: str, result: str):
    with get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO weather_cache (city, result) VALUES (%s, %s)",
            (city.lower(), result)
        )
        cursor.close()


# ── Email Logs ────────────────────────────────────────────────────────────────
def log_email(slack_user_id: str, action: str, recipient: str = None,
              subject: str = None, status: str = "success"):
    with get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO email_logs (slack_user_id, action, recipient, subject, status)
            VALUES (%s, %s, %s, %s, %s)
        """, (slack_user_id, action, recipient, subject, status))
        cursor.close()


# ── Calendar Logs ─────────────────────────────────────────────────────────────
def log_calendar(slack_user_id: str, action: str, event_title: str = None,
                 event_time: datetime = None, status: str = "success"):
    with get_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO calendar_logs (slack_user_id, action, event_title, event_time, status)
            VALUES (%s, %s, %s, %s, %s)
        """, (slack_user_id, action, event_title, event_time, status))
        cursor.close()
