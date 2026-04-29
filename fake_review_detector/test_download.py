import json
import urllib.request
import gzip

url = "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFilesSmall/Software_5.json.gz"
print(f"Downloading from {url}...")
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req) as response:
        with gzip.GzipFile(fileobj=response) as gz:
            lines = []
            for i, line in enumerate(gz):
                if i >= 10:
                    break
                lines.append(json.loads(line))
            for line in lines:
                print(line)
except Exception as e:
    print("Failed:", e)
