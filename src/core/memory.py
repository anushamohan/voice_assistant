"""
Enhanced Conversation Memory System for Bumblebee Voice Assistant
Provides context retention, user preferences, and intelligent conversation flow
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from collections import deque


@dataclass
class ConversationTurn:
    """Represents a single conversation turn"""
    user_input: str
    assistant_response: str
    intent: str
    confidence: float
    timestamp: datetime
    context: Dict[str, Any] = None
    metadata: Dict[str, Any] = None

    def to_dict(self):
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data

    @classmethod
    def from_dict(cls, data):
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)


@dataclass
class UserProfile:
    """User preferences and learned information"""
    name: Optional[str] = None
    preferences: Dict[str, Any] = None
    interests: List[str] = None
    conversation_style: str = "friendly"
    timezone: str = "UTC"
    language: str = "en"
    created_at: datetime = None
    last_interaction: datetime = None

    def __post_init__(self):
        if self.preferences is None:
            self.preferences = {}
        if self.interests is None:
            self.interests = []
        if self.created_at is None:
            self.created_at = datetime.now()


class ConversationMemory:
    """
    Advanced conversation memory with context retention and learning
    """

    def __init__(self,
                 max_history: int = 50,
                 context_window: int = 5,
                 memory_file: str = "conversation_memory.json",
                 user_profile_file: str = "user_profile.json"):

        self.max_history = max_history
        self.context_window = context_window
        self.memory_file = memory_file
        self.user_profile_file = user_profile_file

        # Conversation history
        self.history: deque = deque(maxlen=max_history)
        self.current_session = []

        # User profile and preferences
        self.user_profile = UserProfile()

        # Context tracking
        self.active_topics = []
        self.current_context = {}
        self.ongoing_tasks = {}

        # Load existing data
        self.load_memory()
        self.load_user_profile()

    def add_interaction(self,
                       user_input: str,
                       assistant_response: str,
                       intent: str = "general",
                       confidence: float = 1.0,
                       context: Dict[str, Any] = None):
        """Add a new conversation turn"""

        turn = ConversationTurn(
            user_input=user_input,
            assistant_response=assistant_response,
            intent=intent,
            confidence=confidence,
            timestamp=datetime.now(),
            context=context or {},
            metadata=self._extract_metadata(user_input, assistant_response)
        )

        self.history.append(turn)
        self.current_session.append(turn)

        # Update user profile
        self.user_profile.last_interaction = datetime.now()
        self._learn_from_interaction(turn)

        # Update active context
        self._update_context(turn)

        # Auto-save periodically
        if len(self.history) % 5 == 0:
            self.save_memory()

    def get_conversation_context(self, turns: int = None) -> List[Dict[str, str]]:
        """Get recent conversation context for LLM"""
        if turns is None:
            turns = self.context_window

        recent_turns = list(self.history)[-turns:] if self.history else []

        context = []
        for turn in recent_turns:
            context.append({"role": "user", "content": turn.user_input})
            context.append({"role": "assistant", "content": turn.assistant_response})

        return context

    def get_user_context_summary(self) -> str:
        """Generate a summary of user context for LLM prompts"""
        if not self.user_profile.name and not self.user_profile.preferences:
            return ""

        summary_parts = []

        if self.user_profile.name:
            summary_parts.append(f"User's name: {self.user_profile.name}")

        if self.user_profile.preferences:
            prefs = ", ".join([f"{k}: {v}" for k, v in self.user_profile.preferences.items()])
            summary_parts.append(f"Preferences: {prefs}")

        if self.user_profile.interests:
            interests = ", ".join(self.user_profile.interests)
            summary_parts.append(f"Interests: {interests}")

        if self.active_topics:
            topics = ", ".join(self.active_topics[-3:])
            summary_parts.append(f"Recent topics: {topics}")

        if self.ongoing_tasks:
            tasks = ", ".join(self.ongoing_tasks.keys())
            summary_parts.append(f"Ongoing tasks: {tasks}")

        return " | ".join(summary_parts)

    def learn_user_preference(self, category: str, value: Any):
        """Learn and store user preference"""
        self.user_profile.preferences[category] = value
        self.save_user_profile()

    def add_user_interest(self, interest: str):
        """Add to user's interests"""
        if interest not in self.user_profile.interests:
            self.user_profile.interests.append(interest)
            if len(self.user_profile.interests) > 10:
                self.user_profile.interests = self.user_profile.interests[-10:]
        self.save_user_profile()

    def set_user_name(self, name: str):
        """Set or update user name"""
        self.user_profile.name = name
        self.save_user_profile()

    def start_task(self, task_name: str, task_data: Dict[str, Any]):
        """Start tracking a multi-turn task"""
        self.ongoing_tasks[task_name] = {
            "started_at": datetime.now(),
            "data": task_data,
            "steps_completed": []
        }

    def update_task(self, task_name: str, step: str, data: Any = None):
        """Update progress on ongoing task"""
        if task_name in self.ongoing_tasks:
            self.ongoing_tasks[task_name]["steps_completed"].append({
                "step": step,
                "data": data,
                "timestamp": datetime.now()
            })

    def complete_task(self, task_name: str):
        """Mark task as completed and remove from ongoing"""
        if task_name in self.ongoing_tasks:
            completed_task = self.ongoing_tasks.pop(task_name)
            return completed_task
        return None

    def get_relevant_context(self, query: str) -> Dict[str, Any]:
        """Get contextually relevant information for current query"""
        relevant_info = {
            "recent_context": self.get_conversation_context(3),
            "user_summary": self.get_user_context_summary(),
            "ongoing_tasks": list(self.ongoing_tasks.keys()),
            "active_topics": self.active_topics[-3:] if self.active_topics else []
        }

        query_lower = query.lower()

        # Check for name references
        if self.user_profile.name and ("my name" in query_lower or "i am" in query_lower):
            relevant_info["user_name"] = self.user_profile.name

        # Check for preference-related queries
        for pref_key in self.user_profile.preferences:
            if pref_key.lower() in query_lower:
                relevant_info["relevant_preference"] = {
                    pref_key: self.user_profile.preferences[pref_key]
                }

        # Check for topic continuity
        for turn in reversed(list(self.history)[-5:]):
            if any(word in turn.user_input.lower() for word in query_lower.split()):
                relevant_info["related_conversation"] = {
                    "previous_input": turn.user_input,
                    "previous_response": turn.assistant_response,
                    "when": turn.timestamp.strftime("%Y-%m-%d %H:%M")
                }
                break

        return relevant_info

    def _extract_metadata(self, user_input: str, assistant_response: str) -> Dict[str, Any]:
        """Extract metadata from conversation turn"""
        metadata = {
            "input_length": len(user_input),
            "response_length": len(assistant_response),
            "contains_question": "?" in user_input,
            "contains_name": any(word.istitle() for word in user_input.split()),
            "sentiment": self._simple_sentiment(user_input)
        }

        words = user_input.lower().split()
        potential_topics = [word for word in words if len(word) > 4 and word.isalpha()]
        if potential_topics:
            metadata["topics"] = potential_topics[:3]

        return metadata

    def _simple_sentiment(self, text: str) -> str:
        """Simple sentiment analysis"""
        positive_words = ["good", "great", "awesome", "love", "like", "happy", "excellent"]
        negative_words = ["bad", "hate", "awful", "terrible", "sad", "angry", "frustrated"]

        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)

        if pos_count > neg_count:
            return "positive"
        elif neg_count > pos_count:
            return "negative"
        else:
            return "neutral"

    def _learn_from_interaction(self, turn: ConversationTurn):
        """Learn from conversation turn"""
        # Learn name if mentioned
        if "my name is" in turn.user_input.lower() or "i'm " in turn.user_input.lower():
            words = turn.user_input.split()
            for i, word in enumerate(words):
                if word.lower() in ["name", "i'm", "i"] and i + 1 < len(words):
                    potential_name = words[i + 1].strip(".,!?")
                    if potential_name.isalpha() and potential_name.istitle():
                        self.set_user_name(potential_name)
                        break

        # Learn interests from topics discussed
        if turn.metadata and "topics" in turn.metadata:
            for topic in turn.metadata["topics"]:
                if len(topic) > 2:
                    self.add_user_interest(topic)

        # Learn preferences from explicit statements
        preference_patterns = [
            "i like", "i love", "i prefer", "i enjoy", "my favorite"
        ]
        user_lower = turn.user_input.lower()
        for pattern in preference_patterns:
            if pattern in user_lower:
                after_pattern = user_lower.split(pattern)[1].strip()
                if after_pattern:
                    category = pattern.replace("i ", "").replace("my ", "")
                    self.learn_user_preference(category, after_pattern.split()[0])

    def _update_context(self, turn: ConversationTurn):
        """Update active context and topics"""
        if turn.metadata and "topics" in turn.metadata:
            for topic in turn.metadata["topics"]:
                if topic not in self.active_topics:
                    self.active_topics.append(topic)

        if len(self.active_topics) > 10:
            self.active_topics = self.active_topics[-10:]

        self.current_context[turn.intent] = {
            "last_query": turn.user_input,
            "timestamp": turn.timestamp
        }

        # Clean old context (older than 1 hour)
        cutoff = datetime.now() - timedelta(hours=1)
        self.current_context = {
            k: v for k, v in self.current_context.items()
            if v["timestamp"] > cutoff
        }

    def save_memory(self):
        """Save conversation history to file"""
        try:
            data = {
                "history": [turn.to_dict() for turn in self.history],
                "active_topics": self.active_topics,
                "ongoing_tasks": self._serialize_tasks(self.ongoing_tasks)
            }
            with open(self.memory_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            print(f"Failed to save memory: {e}")

    def load_memory(self):
        """Load conversation history from file"""
        try:
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'r') as f:
                    data = json.load(f)

                self.history = deque([
                    ConversationTurn.from_dict(turn) for turn in data.get("history", [])
                ], maxlen=self.max_history)

                self.active_topics = data.get("active_topics", [])
                self.ongoing_tasks = self._deserialize_tasks(data.get("ongoing_tasks", {}))

        except Exception as e:
            print(f"Failed to load memory: {e}")

    def save_user_profile(self):
        """Save user profile to file"""
        try:
            data = asdict(self.user_profile)
            data['created_at'] = self.user_profile.created_at.isoformat()
            data['last_interaction'] = self.user_profile.last_interaction.isoformat() if self.user_profile.last_interaction else None

            with open(self.user_profile_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Failed to save user profile: {e}")

    def load_user_profile(self):
        """Load user profile from file"""
        try:
            if os.path.exists(self.user_profile_file):
                with open(self.user_profile_file, 'r') as f:
                    data = json.load(f)

                if data.get('created_at'):
                    data['created_at'] = datetime.fromisoformat(data['created_at'])
                if data.get('last_interaction'):
                    data['last_interaction'] = datetime.fromisoformat(data['last_interaction'])

                self.user_profile = UserProfile(**data)
        except Exception as e:
            print(f"Failed to load user profile: {e}")

    def _serialize_tasks(self, tasks: Dict) -> Dict:
        """Serialize tasks for JSON storage"""
        serialized = {}
        for task_name, task_data in tasks.items():
            serialized[task_name] = {
                "started_at": task_data["started_at"].isoformat(),
                "data": task_data["data"],
                "steps_completed": [
                    {
                        "step": step["step"],
                        "data": step["data"],
                        "timestamp": step["timestamp"].isoformat()
                    }
                    for step in task_data["steps_completed"]
                ]
            }
        return serialized

    def _deserialize_tasks(self, tasks_data: Dict) -> Dict:
        """Deserialize tasks from JSON storage"""
        tasks = {}
        for task_name, task_data in tasks_data.items():
            tasks[task_name] = {
                "started_at": datetime.fromisoformat(task_data["started_at"]),
                "data": task_data["data"],
                "steps_completed": [
                    {
                        "step": step["step"],
                        "data": step["data"],
                        "timestamp": datetime.fromisoformat(step["timestamp"])
                    }
                    for step in task_data["steps_completed"]
                ]
            }
        return tasks

    def get_stats(self) -> Dict[str, Any]:
        """Get conversation statistics"""
        if not self.history:
            return {"total_conversations": 0}

        total_turns = len(self.history)
        intents = [turn.intent for turn in self.history]
        intent_counts = {intent: intents.count(intent) for intent in set(intents)}

        avg_confidence = sum(turn.confidence for turn in self.history) / total_turns

        session_length = len(self.current_session)

        return {
            "total_conversations": total_turns,
            "current_session_length": session_length,
            "intent_distribution": intent_counts,
            "average_confidence": avg_confidence,
            "user_name": self.user_profile.name,
            "user_interests_count": len(self.user_profile.interests),
            "active_topics_count": len(self.active_topics),
            "ongoing_tasks_count": len(self.ongoing_tasks)
        }

    def clear_session(self):
        """Clear current session while preserving history"""
        self.current_session = []
        self.current_context = {}

    def reset_memory(self, keep_user_profile: bool = True):
        """Reset conversation memory"""
        self.history.clear()
        self.current_session = []
        self.active_topics = []
        self.current_context = {}
        self.ongoing_tasks = {}

        if not keep_user_profile:
            self.user_profile = UserProfile()

        if os.path.exists(self.memory_file):
            os.remove(self.memory_file)
        if not keep_user_profile and os.path.exists(self.user_profile_file):
            os.remove(self.user_profile_file)


if __name__ == "__main__":
    print("Testing Conversation Memory System...")

    memory = ConversationMemory()

    memory.add_interaction(
        "Hello, my name is John",
        "Nice to meet you, John! How can I help you today?",
        intent="greeting",
        confidence=0.95
    )

    memory.add_interaction(
        "I love pizza and movies",
        "Great! I'll remember that you enjoy pizza and movies.",
        intent="personal_info",
        confidence=0.9
    )

    context = memory.get_relevant_context("Do you remember what I like?")
    print(f"Relevant context: {context}")

    stats = memory.get_stats()
    print(f"Conversation stats: {stats}")

    print("Conversation Memory System working!")
