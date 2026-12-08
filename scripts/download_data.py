"""Download and unzip the UCI 'EMG data for gestures' dataset into data/.
If this fails (network / URL change), download the zip manually from
https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures and unzip it into data/.
"""
import io
import os
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"
os.makedirs("data", exist_ok=True)
print("downloading", URL)
with urllib.request.urlopen(URL) as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall("data")
print("unzipped into ./data  (point --data_dir at the folder that contains the subject folders 01, 02, ...)")
