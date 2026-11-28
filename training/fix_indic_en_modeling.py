from pathlib import Path
from urllib.request import urlopen

url = "https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M/resolve/main/modeling_indictrans.py"
destination = Path("models/indictrans2/indic-en/modeling_indictrans.py")

destination.parent.mkdir(parents=True, exist_ok=True)

try:
    with urlopen(url, timeout=60) as response:
        content = response.read()

    if not content or b"404" in content[:100]:
        raise RuntimeError("Downloaded file appears invalid")

    destination.write_bytes(content)
    print("SUCCESS:", destination)
except Exception as error:
    print("DOWNLOAD FAILED:", error)