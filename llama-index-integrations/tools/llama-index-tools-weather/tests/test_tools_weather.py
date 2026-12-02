import socket
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import pytest
from pyowm.weatherapi30.weather import Weather
from pytest_mock import MockerFixture

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.weather import OpenWeatherMapToolSpec


def test_class() -> None:
    names_of_base_classes = [b.__name__ for b in OpenWeatherMapToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


@pytest.fixture()
def offline_weather(mocker: MockerFixture) -> None:
    mocker.patch.object(
        socket.socket, "connect", side_effect=AssertionError("unexpected network")
    )
    weather = Weather.from_dict(
        {
            "dt": 1_700_000_000,
            "main": {
                "temp": 293.15,
                "temp_max": 295.15,
                "temp_min": 291.15,
                "feels_like": 292.15,
                "humidity": 50,
                "pressure": 1013,
            },
            "wind": {"speed": 3, "deg": 90},
            "clouds": {"all": 0},
        }
    )
    manager = mocker.patch(
        "pyowm.OWM", autospec=True
    ).return_value.weather_manager.return_value
    manager.weather_at_place.return_value.weather = weather
    manager.forecast_at_place.return_value.get_weather_at.return_value = weather
    mocker.patch(
        "pyowm.utils.timestamps.tomorrow",
        return_value=datetime(2024, 1, 2, 12, tzinfo=timezone.utc),
    )


@pytest.mark.usefixtures("offline_weather")
@pytest.mark.parametrize(
    ("tool_name", "metadata"),
    [
        ("weather_at_location", {"weather from": "Paris,FR"}),
        (
            "forecast_tomorrow_at_location",
            {"weather from": "Paris,FR", "forecast for": "2024-01-02"},
        ),
    ],
)
@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        (None, ("20.0°C", "22.0°C", "18.0°C", "19.0°C")),
        ("fahrenheit", ("68.0°F", "71.6°F", "64.4°F", "66.2°F")),
        ("kelvin", ("293.15 K", "295.15 K", "291.15 K", "292.15 K")),
    ],
)
def test_temperature_units(
    tool_name: str,
    metadata: Dict[str, str],
    unit: Optional[str],
    expected: Tuple[str, str, str, str],
) -> None:
    kwargs = {} if unit is None else {"temp_units": unit}
    tools = OpenWeatherMapToolSpec(key="test", **kwargs).to_tool_list()
    tool = next(tool for tool in tools if tool.metadata.name == tool_name)
    (document,) = tool.call(location="Paris,FR").raw_output

    assert document.metadata == metadata
    assert [line for line in document.text.splitlines() if line.startswith("  - ")] == [
        f"  - Current: {expected[0]}",
        f"  - High: {expected[1]}",
        f"  - Low: {expected[2]}",
        f"  - Feels like: {expected[3]}",
    ]


@pytest.mark.usefixtures("offline_weather")
@pytest.mark.parametrize(
    "tool_name", ["weather_at_location", "forecast_tomorrow_at_location"]
)
def test_unknown_temperature_unit(tool_name: str) -> None:
    tools = OpenWeatherMapToolSpec(key="test", temp_units="rankine").to_tool_list()
    tool = next(tool for tool in tools if tool.metadata.name == tool_name)
    with pytest.raises(
        ValueError, match=r"Invalid value for target temperature conversion\s+unit"
    ):
        tool.call(location="Paris,FR")
