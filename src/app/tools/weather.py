"""Weather API client with caching."""
import requests
from typing import Optional, Dict, Any
from functools import lru_cache
from datetime import datetime, timedelta
from src.cfg.setting import get_settings
import logging

logger = logging.getLogger(__name__)


class WeatherCache:
    """Simple in-memory cache for weather data."""

    def __init__(self, ttl: int = 300):
        """Initialize cache with TTL in seconds."""
        self.cache: Dict[str, tuple] = {}
        self.ttl = ttl

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache if not expired."""
        if key in self.cache:
            value, timestamp = self.cache[key]
            if datetime.now() - timestamp < timedelta(seconds=self.ttl):
                logger.debug(f"Cache hit for key: {key}")
                return value
            else:
                del self.cache[key]
        return None

    def set(self, key: str, value: Any) -> None:
        """Set value in cache."""
        self.cache[key] = (value, datetime.now())
        logger.debug(f"Cached value for key: {key}")

    def clear(self) -> None:
        """Clear cache."""
        self.cache.clear()


class WeatherClient:
    """OpenWeatherMap API client."""

    def __init__(self):
        """Initialize weather client."""
        self.settings = get_settings()
        self.api_key = self.settings.OPENWEATHER_API_KEY
        self.base_url = "https://api.openweathermap.org/data/2.5"
        self.cache = WeatherCache(ttl=self.settings.WEATHER_CACHE_TTL)

        if not self.api_key:
            logger.warning("OpenWeather API key not provided. Weather queries will fail.")

    def get_current_weather(self, city: str, units: str = "metric") -> Optional[Dict[str, Any]]:
        """Get current weather for a city."""
        if not self.api_key:
            logger.error("OpenWeather API key not configured")
            return None

        # Check cache first
        cache_key = f"weather_{city}_{units}"
        cached_result = self.cache.get(cache_key)
        if cached_result:
            return cached_result

        try:
            url = f"{self.base_url}/weather"
            params = {
                "q": city,
                "appid": self.api_key,
                "units": units,
            }

            response = requests.get(url, params=params, timeout=5)
            response.raise_for_status()

            data = response.json()
            
            # Extract relevant information
            weather_data = {
                "city": data.get("name", "Unknown"),
                "country": data.get("sys", {}).get("country", ""),
                "temperature": data.get("main", {}).get("temp"),
                "feels_like": data.get("main", {}).get("feels_like"),
                "humidity": data.get("main", {}).get("humidity"),
                "pressure": data.get("main", {}).get("pressure"),
                "description": data.get("weather", [{}])[0].get("description", ""),
                "wind_speed": data.get("wind", {}).get("speed"),
                "cloudiness": data.get("clouds", {}).get("all"),
                "timestamp": datetime.now().isoformat(),
            }

            # Cache the result
            self.cache.set(cache_key, weather_data)
            logger.info(f"Fetched weather for {city}")

            return weather_data

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching weather data: {e}")
            return None

    def get_forecast(self, city: str, days: int = 5, units: str = "metric") -> Optional[Dict[str, Any]]:
        """Get weather forecast for a city."""
        if not self.api_key:
            logger.error("OpenWeather API key not configured")
            return None

        # Check cache first
        cache_key = f"forecast_{city}_{days}_{units}"
        cached_result = self.cache.get(cache_key)
        if cached_result:
            return cached_result

        try:
            url = f"{self.base_url}/forecast"
            params = {
                "q": city,
                "appid": self.api_key,
                "units": units,
                "cnt": days * 8,  # 5-day forecast has 8 data points per day
            }

            response = requests.get(url, params=params, timeout=5)
            response.raise_for_status()

            data = response.json()
            
            # Extract forecast information
            forecast_data = {
                "city": data.get("city", {}).get("name", "Unknown"),
                "country": data.get("city", {}).get("country", ""),
                "forecast": [
                    {
                        "timestamp": item.get("dt_txt", ""),
                        "temperature": item.get("main", {}).get("temp"),
                        "feels_like": item.get("main", {}).get("feels_like"),
                        "description": item.get("weather", [{}])[0].get("description", ""),
                        "humidity": item.get("main", {}).get("humidity"),
                        "wind_speed": item.get("wind", {}).get("speed"),
                    }
                    for item in data.get("list", [])
                ],
            }

            # Cache the result
            self.cache.set(cache_key, forecast_data)
            logger.info(f"Fetched forecast for {city}")

            return forecast_data

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching forecast data: {e}")
            return None

    def format_weather_info(self, weather_data: Dict[str, Any]) -> str:
        """Format weather data as a readable string."""
        if not weather_data:
            return "Unable to retrieve weather information."

        formatted = f"""
Current Weather in {weather_data.get('city')}, {weather_data.get('country')}:
- Temperature: {weather_data.get('temperature')}°C (feels like {weather_data.get('feels_like')}°C)
- Conditions: {weather_data.get('description')}
- Humidity: {weather_data.get('humidity')}%
- Wind Speed: {weather_data.get('wind_speed')} m/s
- Pressure: {weather_data.get('pressure')} hPa
- Cloudiness: {weather_data.get('cloudiness')}%
"""
        return formatted.strip()

    def clear_cache(self) -> None:
        """Clear weather cache."""
        self.cache.clear()
        logger.info("Weather cache cleared")
