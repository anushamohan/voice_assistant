"""
Smart Home Service for Bumblebee Voice Assistant
Home Assistant integration for controlling smart home devices.
"""

import os
import aiohttp
from typing import Dict, List, Any

from ..core.function_calling import register_function


class HomeAssistantClient:
    """Home Assistant API client."""

    def __init__(self):
        self.base_url = os.getenv('HOME_ASSISTANT_URL', 'http://homeassistant.local:8123')
        self.token = os.getenv('HOME_ASSISTANT_TOKEN')
        self.headers = {
            'Authorization': f'Bearer {self.token}' if self.token else '',
            'Content-Type': 'application/json'
        }

    async def get_states(self) -> List[Dict[str, Any]]:
        """Get all entity states."""
        url = f"{self.base_url}/api/states"

        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=self.headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    raise Exception(f"Home Assistant API error: {response.status}")

    async def call_service(self, domain: str, service: str, entity_id: str = None, **kwargs) -> Dict[str, Any]:
        """Call a Home Assistant service."""
        url = f"{self.base_url}/api/services/{domain}/{service}"

        data = {}
        if entity_id:
            data['entity_id'] = entity_id
        data.update(kwargs)

        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=self.headers, json=data) as response:
                if response.status in [200, 201]:
                    return await response.json() if response.content_length else {"success": True}
                else:
                    error_text = await response.text()
                    raise Exception(f"Home Assistant service call failed: {response.status} - {error_text}")

    async def get_entity_state(self, entity_id: str) -> Dict[str, Any]:
        """Get state of a specific entity."""
        url = f"{self.base_url}/api/states/{entity_id}"

        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=self.headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    raise Exception(f"Entity not found: {entity_id}")


# Global Home Assistant client
home_assistant = HomeAssistantClient()


@register_function(
    name="control_lights",
    description="Turn lights on or off, or adjust brightness",
    category="smart_home",
    requires_confirmation=True
)
async def control_lights(action: str, location: str = "all", brightness: int = None, color: str = None) -> str:
    """Control smart lights."""
    try:
        if not home_assistant.token:
            return "Home Assistant not configured. Please set HOME_ASSISTANT_TOKEN environment variable."

        location_mapping = {
            "living room": "light.living_room",
            "bedroom": "light.bedroom",
            "kitchen": "light.kitchen",
            "all": "group.all_lights"
        }

        entity_id = location_mapping.get(location.lower())
        if not entity_id:
            states = await home_assistant.get_states()
            light_entities = [s for s in states if s['entity_id'].startswith('light.') and location.lower() in s.get('attributes', {}).get('friendly_name', '').lower()]

            if light_entities:
                entity_id = light_entities[0]['entity_id']
            else:
                return f"Could not find lights for location: {location}"

        if action.lower() in ["on", "turn on", "enable"]:
            service_data = {}
            if brightness is not None:
                service_data['brightness'] = int(brightness * 2.55)

            await home_assistant.call_service("light", "turn_on", entity_id, **service_data)
            result = f"Turned on lights in {location}"
            if brightness:
                result += f" at {brightness}% brightness"

        elif action.lower() in ["off", "turn off", "disable"]:
            await home_assistant.call_service("light", "turn_off", entity_id)
            result = f"Turned off lights in {location}"

        elif action.lower() in ["dim", "brighten", "brightness"]:
            if brightness is None:
                return "Please specify brightness level (0-100)"

            service_data = {'brightness': int(brightness * 2.55)}
            await home_assistant.call_service("light", "turn_on", entity_id, **service_data)
            result = f"Set {location} lights to {brightness}% brightness"

        else:
            return f"Unknown lighting action: {action}. Use 'on', 'off', or 'brightness'."

        return result

    except Exception as e:
        return f"Failed to control lights: {str(e)}"


@register_function(
    name="control_thermostat",
    description="Control thermostat temperature and mode",
    category="smart_home",
    requires_confirmation=True
)
async def control_thermostat(action: str, temperature: float = None, mode: str = None) -> str:
    """Control smart thermostat."""
    try:
        if not home_assistant.token:
            return "Home Assistant not configured."

        states = await home_assistant.get_states()
        climate_entities = [s for s in states if s['entity_id'].startswith('climate.')]

        if not climate_entities:
            return "No thermostat found"

        entity_id = climate_entities[0]['entity_id']

        if action.lower() == "set_temperature":
            if temperature is None:
                return "Please specify temperature"

            await home_assistant.call_service("climate", "set_temperature", entity_id, temperature=temperature)
            return f"Set thermostat to {temperature}°"

        elif action.lower() == "set_mode":
            if mode is None:
                return "Please specify mode (heat, cool, auto, off)"

            await home_assistant.call_service("climate", "set_hvac_mode", entity_id, hvac_mode=mode)
            return f"Set thermostat mode to {mode}"

        elif action.lower() == "status":
            state = await home_assistant.get_entity_state(entity_id)
            current_temp = state.get('attributes', {}).get('current_temperature')
            target_temp = state.get('attributes', {}).get('temperature')
            mode = state['state']

            response = f"Thermostat Status:\n"
            response += f"Current Temperature: {current_temp}°\n"
            response += f"Target Temperature: {target_temp}°\n"
            response += f"Mode: {mode.title()}"

            return response

        else:
            return "Available actions: set_temperature, set_mode, status"

    except Exception as e:
        return f"Failed to control thermostat: {str(e)}"


@register_function(
    name="get_all_devices",
    description="Get status of all smart home devices",
    category="smart_home"
)
async def get_all_devices() -> str:
    """Get status of all smart home devices."""
    try:
        if not home_assistant.token:
            return "Home Assistant not configured."

        states = await home_assistant.get_states()

        lights = [s for s in states if s['entity_id'].startswith('light.')]
        switches = [s for s in states if s['entity_id'].startswith('switch.')]
        locks = [s for s in states if s['entity_id'].startswith('lock.')]
        climate = [s for s in states if s['entity_id'].startswith('climate.')]

        response = "Smart Home Device Status:\n\n"

        if lights:
            response += "**Lights:**\n"
            for light in lights[:5]:
                name = light.get('attributes', {}).get('friendly_name', light['entity_id'])
                state = light['state']
                response += f"- {name}: {state.title()}\n"
            response += "\n"

        if switches:
            response += "**Switches:**\n"
            for switch in switches[:5]:
                name = switch.get('attributes', {}).get('friendly_name', switch['entity_id'])
                state = switch['state']
                response += f"- {name}: {state.title()}\n"
            response += "\n"

        if locks:
            response += "**Locks:**\n"
            for lock in locks:
                name = lock.get('attributes', {}).get('friendly_name', lock['entity_id'])
                state = lock['state']
                response += f"- {name}: {state.title()}\n"
            response += "\n"

        if climate:
            response += "**Climate:**\n"
            for device in climate:
                name = device.get('attributes', {}).get('friendly_name', device['entity_id'])
                current_temp = device.get('attributes', {}).get('current_temperature', 'N/A')
                target_temp = device.get('attributes', {}).get('temperature', 'N/A')
                response += f"- {name}: {current_temp}° -> {target_temp}°\n"
            response += "\n"

        if not any([lights, switches, locks, climate]):
            response += "No smart home devices found."

        return response.strip()

    except Exception as e:
        return f"Failed to get device status: {str(e)}"
