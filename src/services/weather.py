"""
Weather Service for Bumblebee Voice Assistant
Provides weather information using OpenWeatherMap API.
"""

import os
import aiohttp
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from ..core.function_calling import register_function


@dataclass
class WeatherData:
    """Weather data container."""
    location: str
    temperature: float
    description: str
    humidity: int
    wind_speed: float
    feels_like: float
    timestamp: datetime


class WeatherService:
    """Weather service using OpenWeatherMap API."""

    def __init__(self):
        self.api_key = os.getenv('OPENWEATHER_API_KEY')
        self.base_url = "http://api.openweathermap.org/data/2.5"

    async def get_current_weather(self, location: str, units: str = "metric") -> WeatherData:
        """Get current weather for a location."""
        if not self.api_key:
            raise Exception("OpenWeatherMap API key not found. Set OPENWEATHER_API_KEY environment variable.")

        url = f"{self.base_url}/weather"
        params = {
            "q": location,
            "appid": self.api_key,
            "units": units
        }

        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return WeatherData(
                        location=data["name"],
                        temperature=data["main"]["temp"],
                        description=data["weather"][0]["description"],
                        humidity=data["main"]["humidity"],
                        wind_speed=data["wind"]["speed"],
                        feels_like=data["main"]["feels_like"],
                        timestamp=datetime.now()
                    )
                else:
                    error_data = await response.json()
                    raise Exception(f"Weather API error: {error_data.get('message', 'Unknown error')}")

    async def get_weather_forecast(self, location: str, days: int = 5, units: str = "metric") -> List[Dict[str, Any]]:
        """Get weather forecast for a location."""
        if not self.api_key:
            raise Exception("OpenWeatherMap API key not found.")

        url = f"{self.base_url}/forecast"
        params = {
            "q": location,
            "appid": self.api_key,
            "units": units,
            "cnt": days * 8
        }

        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    forecasts = []

                    for item in data["list"]:
                        forecasts.append({
                            "datetime": datetime.fromtimestamp(item["dt"]),
                            "temperature": item["main"]["temp"],
                            "description": item["weather"][0]["description"],
                            "humidity": item["main"]["humidity"],
                            "wind_speed": item["wind"]["speed"]
                        })

                    return forecasts
                else:
                    error_data = await response.json()
                    raise Exception(f"Weather API error: {error_data.get('message', 'Unknown error')}")


# Global weather service instance
weather_service = WeatherService()


@register_function(
    name="get_weather",
    description="Get current weather for a specific location",
    category="weather"
)
async def get_weather(location: str, units: str = "metric") -> str:
    """Get current weather information."""
    try:
        weather = await weather_service.get_current_weather(location, units)

        temp_unit = "°C" if units == "metric" else "°F"
        wind_unit = "m/s" if units == "metric" else "mph"

        response = f"Weather in {weather.location}:\n"
        response += f"Temperature: {weather.temperature}{temp_unit} (feels like {weather.feels_like}{temp_unit})\n"
        response += f"Condition: {weather.description.title()}\n"
        response += f"Humidity: {weather.humidity}%\n"
        response += f"Wind Speed: {weather.wind_speed} {wind_unit}"

        return response

    except Exception as e:
        return f"Sorry, I couldn't get the weather information: {str(e)}"


@register_function(
    name="get_weather_forecast",
    description="Get weather forecast for a specific location",
    category="weather"
)
async def get_weather_forecast(location: str, days: int = 3) -> str:
    """Get weather forecast for the next few days."""
    try:
        forecasts = await weather_service.get_weather_forecast(location, days)

        response = f"Weather forecast for {location}:\n\n"

        # Group by day
        daily_forecasts = {}
        for forecast in forecasts:
            date_key = forecast["datetime"].date()
            if date_key not in daily_forecasts:
                daily_forecasts[date_key] = []
            daily_forecasts[date_key].append(forecast)

        for date, day_forecasts in list(daily_forecasts.items())[:days]:
            avg_temp = sum(f["temperature"] for f in day_forecasts) / len(day_forecasts)
            descriptions = [f["description"] for f in day_forecasts]
            main_description = max(set(descriptions), key=descriptions.count)

            response += f"{date.strftime('%A, %B %d')}:\n"
            response += f"  Average Temperature: {avg_temp:.1f}°C\n"
            response += f"  Condition: {main_description.title()}\n\n"

        return response.strip()

    except Exception as e:
        return f"Sorry, I couldn't get the weather forecast: {str(e)}"
