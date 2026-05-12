from langchain_core.tools import tool
from datetime import datetime
import requests


@tool
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """获取当前本地时间，可指定输出格式。默认格式: YYYY-MM-DD HH:MM:SS"""
    return datetime.now().strftime(format)


@tool
def get_internet_time() -> str:
    """获取当前互联网时间（UTC），不受本地时区影响。"""
    try:
        response = requests.get("http://worldtimeapi.org/api/timezone/Etc/UTC", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return f"UTC时间: {data['datetime']}\n时区: {data['timezone']}"
        else:
            return f"获取互联网时间失败: HTTP {response.status_code}"
    except Exception as e:
        return f"获取互联网时间失败: {str(e)}"


@tool
def get_time_in_city(city: str) -> str:
    """获取指定城市或时区的当前时间。"""
    timezone_map = {
        "北京": "Asia/Shanghai",
        "上海": "Asia/Shanghai",
        "东京": "Asia/Tokyo",
        "纽约": "America/New_York",
        "伦敦": "Europe/London",
        "巴黎": "Europe/Paris",
        "悉尼": "Australia/Sydney",
        "洛杉矶": "America/Los_Angeles",
    }

    timezone = timezone_map.get(city)
    if not timezone:
        available = ", ".join(timezone_map.keys())
        return f"未知城市: {city}。可用城市: {available}"

    try:
        response = requests.get(f"http://worldtimeapi.org/api/timezone/{timezone}", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return f"{city}时间: {data['datetime']}"
        else:
            return f"获取{city}时间失败: HTTP {response.status_code}"
    except Exception as e:
        return f"获取{city}时间失败: {str(e)}"


@tool
def calculate_time_difference(city1: str, city2: str) -> str:
    """计算两个城市之间的时差（小时）。"""
    timezone_map = {
        "北京": "Asia/Shanghai",
        "上海": "Asia/Shanghai",
        "东京": "Asia/Tokyo",
        "纽约": "America/New_York",
        "伦敦": "Europe/London",
        "巴黎": "Europe/Paris",
        "悉尼": "Australia/Sydney",
        "洛杉矶": "America/Los_Angeles",
    }

    if city1 not in timezone_map or city2 not in timezone_map:
        return "未知城市，请使用支持的城市查询时差"

    try:
        tz1 = timezone_map[city1]
        tz2 = timezone_map[city2]

        response1 = requests.get(f"http://worldtimeapi.org/api/timezone/{tz1}", timeout=5)
        response2 = requests.get(f"http://worldtimeapi.org/api/timezone/{tz2}", timeout=5)

        if response1.status_code == 200 and response2.status_code == 200:
            utc_offset1 = response1.json()['utc_offset']
            utc_offset2 = response2.json()['utc_offset']

            from datetime import timedelta
            offset1 = timedelta(hours=int(utc_offset1[:3]), minutes=int(utc_offset1[4:6])) if utc_offset1[3] == ':' else timedelta(hours=int(utc_offset1[:3]))
            offset2 = timedelta(hours=int(utc_offset2[:3]), minutes=int(utc_offset2[4:6])) if utc_offset2[3] == ':' else timedelta(hours=int(utc_offset2[:3]))

            diff_hours = (offset1 - offset2).total_seconds() / 3600
            return f"{city1} 与 {city2} 的时差: {diff_hours:.1f} 小时"
        else:
            return "获取时差信息失败"
    except Exception as e:
        return f"计算时差失败: {str(e)}"


@tool
def get_my_weather() -> str:
    """获取当前用户所在位置的天气信息，包括未来7天预报。使用此工具获取基于您当前IP地址的当地天气。"""
    try:
        response = requests.get("https://wttr.in/?format=j1", timeout=10)
        if response.status_code == 200:
            data = response.json()
            current = data.get('current_condition', [{}])[0]
            nearest_area = data.get('nearest_area', [{}])[0]

            country = nearest_area.get('country', [{}])[0].get('value', '未知')
            region = nearest_area.get('region', [{}])[0].get('value', '未知')
            area = nearest_area.get('areaName', [{}])[0].get('value', '未知')

            result = f"📍 您处于: {area}, {region}, {country}\n\n"
            result += f"🌡️ 当前温度: {current.get('temp_C', 'N/A')}°C\n"
            result += f"🌡️ 体感温度: {current.get('FeelsLikeC', 'N/A')}°C\n"
            result += f"☁️ 天气状况: {current.get('weatherDesc', [{}])[0].get('value', 'N/A')}\n"
            result += f"💨 风速: {current.get('windspeedKmph', 'N/A')} km/h\n"
            result += f"💧 湿度: {current.get('humidity', 'N/A')}%\n"
            result += f"👁️ 能见度: {current.get('visibility', 'N/A')} km\n"

            result += "\n📅 未来7天天气预报:\n"
            for day in data.get('weather', [])[:7]:
                date = day.get('date', 'N/A')
                max_temp = day.get('maxtempC', 'N/A')
                min_temp = day.get('mintempC', 'N/A')
                desc = day.get('hourly', [{}])[0].get('weatherDesc', [{}])[0].get('value', 'N/A')
                result += f"  📆 {date}: {desc}, {min_temp}~{max_temp}°C\n"

            return result
        else:
            return f"获取天气失败: HTTP {response.status_code}"
    except Exception as e:
        return f"获取天气失败: {str(e)}"


@tool
def get_weather_by_city(city: str) -> str:
    """查询指定城市的天气信息，包括未来7天预报。"""
    try:
        city_encoded = requests.utils.quote(city)
        response = requests.get(f"https://wttr.in/{city_encoded}?format=j1", timeout=10)
        if response.status_code == 200:
            data = response.json()
            current = data.get('current_condition', [{}])[0]
            nearest_area = data.get('nearest_area', [{}])[0]
            location = nearest_area.get('areaName', [{}])[0].get('value', city)

            result = f"📍 {location} 天气\n"
            result += f"温度: {current.get('temp_C', 'N/A')}°C\n"
            result += f"体感温度: {current.get('FeelsLikeC', 'N/A')}°C\n"
            result += f"天气: {current.get('weatherDesc', [{}])[0].get('value', 'N/A')}\n"
            result += f"风速: {current.get('windspeedKmph', 'N/A')} km/h\n"
            result += f"湿度: {current.get('humidity', 'N/A')}%\n"

            result += "\n📅 未来7天预报:\n"
            for day in data.get('weather', [])[:7]:
                date = day.get('date', 'N/A')
                max_temp = day.get('maxtempC', 'N/A')
                min_temp = day.get('mintempC', 'N/A')
                desc = day.get('hourly', [{}])[0].get('weatherDesc', [{}])[0].get('value', 'N/A')
                result += f"  {date}: {desc}, {min_temp}~{max_temp}°C\n"

            return result
        else:
            return f"获取{city}天气失败: HTTP {response.status_code}"
    except Exception as e:
        return f"获取{city}天气失败: {str(e)}"


TOOLS = [get_current_time, get_internet_time, get_time_in_city, calculate_time_difference,
         get_my_weather, get_weather_by_city]