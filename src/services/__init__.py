"""
Service integrations for Bumblebee Voice Assistant.
Weather, reminders, smart home, and web services.
"""

from .weather import WeatherService, get_weather, get_weather_forecast
from .reminders import ReminderDatabase, create_reminder, get_reminders, complete_reminder
from .smart_home import HomeAssistantClient, control_lights, control_thermostat
from .web import search_web, search_wikipedia, get_news, get_definition

__all__ = [
    # Weather
    "WeatherService",
    "get_weather",
    "get_weather_forecast",
    # Reminders
    "ReminderDatabase",
    "create_reminder",
    "get_reminders",
    "complete_reminder",
    # Smart Home
    "HomeAssistantClient",
    "control_lights",
    "control_thermostat",
    # Web
    "search_web",
    "search_wikipedia",
    "get_news",
    "get_definition"
]
