from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from io import BytesIO

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
project_dir = Path(__file__).resolve().parent
dataset_dir = project_dir / "dataset"
dataset_dir.mkdir(exist_ok=True)

print("Downloading official UCI Student Performance dataset...")
request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urlopen(request, timeout=60) as response:
    archive_bytes = response.read()

with ZipFile(BytesIO(archive_bytes)) as outer:
    nested = [n for n in outer.namelist() if n.lower().endswith(".zip")]
    if nested:
        with ZipFile(BytesIO(outer.read(nested[0]))) as data:
            for filename in ("student-mat.csv", "student-por.csv"):
                match = next((n for n in data.namelist() if n.endswith(filename)), None)
                if match is None:
                    raise FileNotFoundError(filename + " not found in UCI archive")
                (dataset_dir / filename).write_bytes(data.read(match))
    else:
        for filename in ("student-mat.csv", "student-por.csv"):
            match = next((n for n in outer.namelist() if n.endswith(filename)), None)
            if match:
                (dataset_dir / filename).write_bytes(outer.read(match))

print("\nDownload complete:")
for filename in ("student-mat.csv", "student-por.csv"):
    p = dataset_dir / filename
    if p.exists():
        print(f"{filename}: {p.stat().st_size:,} bytes")
print("\nWe will start with dataset/student-mat.csv")
