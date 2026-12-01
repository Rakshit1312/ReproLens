"""weather-cli entry point."""
import httpx


def forecast(city: str) -> str:
    return httpx.get(f"https://wttr.in/{city}?format=3", timeout=10).text
