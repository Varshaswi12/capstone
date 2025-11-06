import requests, json

url = "http://127.0.0.1:5000/predict"
payload = {
    "state": "Karnataka",
    "resolution": "hour",
    "last_timestamp": "2025-11-04 20:00:00",
    "last_readings": [120.5, 122.3, 121.8, 123.0, 124.2, 125.0, 126.3, 127.1, 126.8, 128.0],
    "horizon": 24
}

res = requests.post(url, json=payload)
print(json.dumps(res.json(), indent=2))
