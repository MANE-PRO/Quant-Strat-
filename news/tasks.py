import requests

from news.config import API_KEY


def get_news(category="business", country="in"):
    url = f"https://newsdata.io/api/1/latest?apikey={API_KEY}&category={category}&language=en&country={country}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        print(data)
        return data
    else:
        print("Request Failed: ", response.status_code)
        return response
