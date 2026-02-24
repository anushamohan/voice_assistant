"""
Reminders Service for Bumblebee Voice Assistant
Provides reminder management with SQLite storage.
"""

import os
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

from ..core.function_calling import register_function


class ReminderDatabase:
    """SQLite database for storing reminders."""

    def __init__(self, db_path: str = "reminders.db"):
        self.db_path = db_path
        self.init_database()

    def init_database(self):
        """Initialize the reminders database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT,
                scheduled_time TIMESTAMP,
                created_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                completed BOOLEAN DEFAULT FALSE,
                category TEXT DEFAULT 'general',
                priority INTEGER DEFAULT 1,
                recurring TEXT DEFAULT NULL
            )
        ''')

        conn.commit()
        conn.close()

    def add_reminder(self,
                    title: str,
                    description: str = None,
                    scheduled_time: datetime = None,
                    category: str = "general",
                    priority: int = 1,
                    recurring: str = None) -> int:
        """Add a new reminder."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO reminders (title, description, scheduled_time, category, priority, recurring)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (title, description, scheduled_time, category, priority, recurring))

        reminder_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return reminder_id

    def get_reminders(self,
                     completed: bool = False,
                     category: str = None,
                     upcoming_hours: int = None) -> List[Dict[str, Any]]:
        """Get reminders with optional filtering."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = "SELECT * FROM reminders WHERE completed = ?"
        params = [completed]

        if category:
            query += " AND category = ?"
            params.append(category)

        if upcoming_hours:
            future_time = datetime.now() + timedelta(hours=upcoming_hours)
            query += " AND scheduled_time <= ?"
            params.append(future_time)

        query += " ORDER BY scheduled_time ASC"

        cursor.execute(query, params)
        rows = cursor.fetchall()

        reminders = []
        for row in rows:
            reminders.append({
                "id": row[0],
                "title": row[1],
                "description": row[2],
                "scheduled_time": datetime.fromisoformat(row[3]) if row[3] else None,
                "created_time": datetime.fromisoformat(row[4]),
                "completed": bool(row[5]),
                "category": row[6],
                "priority": row[7],
                "recurring": row[8]
            })

        conn.close()
        return reminders

    def complete_reminder(self, reminder_id: int) -> bool:
        """Mark a reminder as completed."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            UPDATE reminders SET completed = TRUE WHERE id = ?
        ''', (reminder_id,))

        success = cursor.rowcount > 0
        conn.commit()
        conn.close()

        return success

    def delete_reminder(self, reminder_id: int) -> bool:
        """Delete a reminder."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('DELETE FROM reminders WHERE id = ?', (reminder_id,))

        success = cursor.rowcount > 0
        conn.commit()
        conn.close()

        return success


# Global reminder database instance
reminder_db = ReminderDatabase()


def parse_time_string(time_str: str) -> Optional[datetime]:
    """Parse natural language time strings."""
    now = datetime.now()
    time_str = time_str.lower().strip()

    # Handle relative times
    if "in" in time_str:
        if "minute" in time_str:
            try:
                minutes = int(time_str.split("in")[1].split("minute")[0].strip())
                return now + timedelta(minutes=minutes)
            except ValueError:
                pass
        elif "hour" in time_str:
            try:
                hours = int(time_str.split("in")[1].split("hour")[0].strip())
                return now + timedelta(hours=hours)
            except ValueError:
                pass
        elif "day" in time_str:
            try:
                days = int(time_str.split("in")[1].split("day")[0].strip())
                return now + timedelta(days=days)
            except ValueError:
                pass

    # Handle specific times
    if "tomorrow" in time_str:
        if "at" in time_str:
            time_part = time_str.split("at")[1].strip()
            try:
                time_obj = datetime.strptime(time_part, "%H:%M").time()
                tomorrow = now.date() + timedelta(days=1)
                return datetime.combine(tomorrow, time_obj)
            except ValueError:
                return now + timedelta(days=1)
        else:
            return now + timedelta(days=1)

    if "today" in time_str and "at" in time_str:
        time_part = time_str.split("at")[1].strip()
        try:
            time_obj = datetime.strptime(time_part, "%H:%M").time()
            return datetime.combine(now.date(), time_obj)
        except ValueError:
            pass

    # Try direct time parsing
    time_formats = [
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%H:%M",
        "%I:%M %p",
        "%B %d at %H:%M",
        "%B %d, %Y at %H:%M"
    ]

    for format_str in time_formats:
        try:
            parsed_time = datetime.strptime(time_str, format_str)
            if format_str in ["%H:%M", "%I:%M %p"]:
                return datetime.combine(now.date(), parsed_time.time())
            return parsed_time
        except ValueError:
            continue

    return None


@register_function(
    name="create_reminder",
    description="Create a new reminder with optional scheduling",
    category="productivity"
)
def create_reminder(title: str,
                   description: str = None,
                   when: str = None,
                   category: str = "general",
                   priority: int = 1) -> str:
    """Create a new reminder."""
    try:
        scheduled_time = None
        if when:
            scheduled_time = parse_time_string(when)

        reminder_id = reminder_db.add_reminder(
            title=title,
            description=description,
            scheduled_time=scheduled_time,
            category=category,
            priority=priority
        )

        response = f"Reminder created successfully (ID: {reminder_id})\n"
        response += f"Title: {title}\n"
        if description:
            response += f"Description: {description}\n"
        if scheduled_time:
            response += f"Scheduled for: {scheduled_time.strftime('%Y-%m-%d %H:%M')}\n"
        else:
            response += "No specific time set\n"
        response += f"Category: {category}"

        return response

    except Exception as e:
        return f"Failed to create reminder: {str(e)}"


@register_function(
    name="get_reminders",
    description="Get upcoming or all reminders",
    category="productivity"
)
def get_reminders(category: str = None, upcoming_hours: int = 24) -> str:
    """Get reminders, optionally filtered."""
    try:
        reminders = reminder_db.get_reminders(
            completed=False,
            category=category,
            upcoming_hours=upcoming_hours
        )

        if not reminders:
            if category:
                return f"No upcoming reminders in category '{category}'"
            else:
                return "No upcoming reminders"

        response = f"Upcoming reminders ({len(reminders)}):\n\n"

        for reminder in reminders:
            response += f"- {reminder['title']} (ID: {reminder['id']})\n"
            if reminder['description']:
                response += f"  {reminder['description']}\n"
            if reminder['scheduled_time']:
                response += f"  Scheduled: {reminder['scheduled_time'].strftime('%Y-%m-%d %H:%M')}\n"
            response += f"  Category: {reminder['category']} | Priority: {reminder['priority']}\n\n"

        return response.strip()

    except Exception as e:
        return f"Failed to get reminders: {str(e)}"


@register_function(
    name="complete_reminder",
    description="Mark a reminder as completed",
    category="productivity"
)
def complete_reminder(reminder_id: int) -> str:
    """Complete a reminder."""
    try:
        success = reminder_db.complete_reminder(reminder_id)

        if success:
            return f"Reminder {reminder_id} marked as completed!"
        else:
            return f"Reminder {reminder_id} not found"

    except Exception as e:
        return f"Failed to complete reminder: {str(e)}"
