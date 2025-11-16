"""Tests for weather tool functionality."""
import pytest
from unittest.mock import Mock, patch
from src.app.tools.weather import WeatherClient


class TestWeatherToolAPI:
    """Test weather tool API interactions."""
    
    @patch('requests.get')
    def test_weather_api_response_parsing(self, mock_get):
        """Test correct parsing of weather API response."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "Paris",
            "sys": {"country": "FR"},
            "main": {
                "temp": 12,
                "feels_like": 10,
                "humidity": 75,
                "pressure": 1015,
            },
            "weather": [{"description": "Rainy"}],
            "wind": {"speed": 8},
            "clouds": {"all": 90},
        }
        mock_get.return_value = mock_response
        
        client = WeatherClient()
        result = client.get_current_weather("Paris")
        
        assert result["city"] == "Paris"
        assert result["country"] == "FR"
        assert result["temperature"] == 12
        assert result["description"] == "Rainy"
        assert result["wind_speed"] == 8
    
    @patch('requests.get')
    def test_weather_api_timeout_handling(self, mock_get):
        """Test timeout handling in weather API."""
        import requests
        mock_get.side_effect = requests.Timeout("Request timed out")
        
        client = WeatherClient()
        result = client.get_current_weather("London")
        
        assert result is None
    
    @patch('requests.get')
    def test_forecast_data_retrieval(self, mock_get):
        """Test weather forecast retrieval."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "city": {"name": "London", "country": "GB"},
            "list": [
                {
                    "dt_txt": "2024-01-15 12:00:00",
                    "main": {"temp": 8, "feels_like": 6, "humidity": 70},
                    "weather": [{"description": "Cloudy"}],
                    "wind": {"speed": 5},
                },
                {
                    "dt_txt": "2024-01-15 18:00:00",
                    "main": {"temp": 5, "feels_like": 2, "humidity": 80},
                    "weather": [{"description": "Rainy"}],
                    "wind": {"speed": 10},
                },
            ]
        }
        mock_get.return_value = mock_response
        
        client = WeatherClient()
        result = client.get_forecast("London", days=1)
        
        assert result is not None
        assert len(result["forecast"]) == 2
        assert result["forecast"][0]["temperature"] == 8
        assert result["forecast"][1]["description"] == "Rainy"


class TestWeatherCaching:
    """Test weather data caching."""
    
    @patch('requests.get')
    def test_cache_prevents_duplicate_calls(self, mock_get):
        """Test that caching prevents duplicate API calls."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "London",
            "sys": {"country": "GB"},
            "main": {"temp": 10, "feels_like": 8, "humidity": 70, "pressure": 1013},
            "weather": [{"description": "Cloudy"}],
            "wind": {"speed": 5},
            "clouds": {"all": 70},
        }
        mock_get.return_value = mock_response
        
        client = WeatherClient()
        
        # First call
        result1 = client.get_current_weather("London")
        assert mock_get.call_count == 1
        
        # Second call should hit cache
        result2 = client.get_current_weather("London")
        assert mock_get.call_count == 1  # No additional call
        assert result1 == result2
    
    def test_cache_ttl_expiration(self):
        """Test cache TTL expiration."""
        from src.app.tools.weather import WeatherCache
        import time
        
        cache = WeatherCache(ttl=1)
        cache.set("test_key", "test_value")
        
        # Should be in cache
        assert cache.get("test_key") == "test_value"
        
        # Wait for expiration
        time.sleep(1.1)
        
        # Should be expired
        assert cache.get("test_key") is None


class TestWeatherFormatting:
    """Test weather data formatting."""
    
    def test_weather_info_formatting(self):
        """Test weather info is properly formatted."""
        client = WeatherClient()
        weather_data = {
            "city": "Tokyo",
            "country": "JP",
            "temperature": 20,
            "feels_like": 19,
            "description": "Sunny",
            "humidity": 60,
            "wind_speed": 3,
            "pressure": 1010,
            "cloudiness": 20,
        }
        
        formatted = client.format_weather_info(weather_data)
        
        assert "Tokyo" in formatted
        assert "JP" in formatted
        assert "20°C" in formatted
        assert "Sunny" in formatted
        assert "60%" in formatted
    
    def test_none_weather_data_formatting(self):
        """Test formatting with None weather data."""
        client = WeatherClient()
        
        formatted = client.format_weather_info(None)
        
        assert "Unable to retrieve" in formatted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
