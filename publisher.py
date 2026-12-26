"""Virtual IoT nodes: publish data, report online/offline, accept commands,
and switch an air purifier locally (edge logic).
  python publisher.py --city Bhopal      |  python publisher.py --all"""
import argparse, json, time
import paho.mqtt.client as mqtt
from common import BROKER, PORT, BASE_TOPIC, DEFAULT_CITY, CITY_COORDS
from live_feed import run_cities

ON_AT, OFF_AT = 200, 180   # hysteresis: avoids rapid ON/OFF switching

class Node:
    def __init__(self, city):
        self.id, self.city = city.lower(), city
        self.mode, self.on, self.aqi = "auto", False, 0
        c = self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        c.will_set(self.topic("status"), "offline", qos=1, retain=True)  # Last Will
        c.on_connect, c.on_message = self.on_connect, self.on_command
        c.connect(BROKER, PORT, 30)
        c.loop_start()

    def topic(self, kind):
        return f"{BASE_TOPIC}/{self.id}/{kind}"

    def on_connect(self, c, u, flags, rc, props=None):
        c.publish(self.topic("status"), "online", qos=1, retain=True)
        c.subscribe(self.topic("cmd"), qos=1)
        self.apply()

    def on_command(self, c, u, msg):
        mode = msg.payload.decode(errors="ignore")
        if mode in ("auto", "on", "off"):
            self.mode = mode
            self.apply()

    def apply(self):
        if self.mode == "auto":
            if self.aqi > ON_AT: self.on = True
            elif self.aqi < OFF_AT: self.on = False
        else:
            self.on = self.mode == "on"
        state = {"mode": self.mode, "purifier": "ON" if self.on else "OFF"}
        self.client.publish(self.topic("state"), json.dumps(state), qos=1, retain=True)

    def emit(self, p):
        self.aqi = p["AQI"]
        p["node_id"] = self.id
        self.client.publish(self.topic("data"), json.dumps(p), qos=1)
        self.apply()
        print("sent", self.id, p["date"], "AQI", p["AQI"], "| purifier", "ON" if self.on else "OFF")

    def stop(self):
        self.client.publish(self.topic("status"), "offline", qos=1, retain=True).wait_for_publish(2)
        self.client.disconnect()

ap = argparse.ArgumentParser()
ap.add_argument("--city", default=DEFAULT_CITY, choices=list(CITY_COORDS))
ap.add_argument("--all", action="store_true")
ap.add_argument("--interval", type=float, default=2.0)
a = ap.parse_args()

nodes = [Node(c) for c in (CITY_COORDS if a.all else [a.city])]
for n in nodes:
    run_cities([n.city], n.emit, a.interval, fallback_replay=not a.all)
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    for n in nodes:
        n.stop()
