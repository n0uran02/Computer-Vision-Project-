"""Download the two public test clips (from github.com/olgarose/ParkingLot) into data/."""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/olgarose/ParkingLot/master/parking_lot/videos/"
os.makedirs("data", exist_ok=True)
for src, dst in (("parking_lot_1.mp4", "data/lot1.mp4"), ("parking_lot_2.mp4", "data/lot2.mp4")):
    if not os.path.exists(dst):
        print("downloading", dst)
        urllib.request.urlretrieve(BASE + src, dst)
print("data ready")
