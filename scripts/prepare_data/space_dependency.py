"""Prepare the pinned public controller for the SPACE adapter's zip import."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

REVISION = "5a073bcc303f006834bfb6ae0010c11747ded615"
DIGEST = "3fa0be67213b7518f8707d2a3f4d1a1d654d712df3558ed841cb7e0726f7f6da"


def prepare(target):
    url = f"https://codeload.github.com/GilliaN-HJ/SPACE/zip/{REVISION}"
    with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as source:
        if source.comment.decode() != REVISION:
            raise ValueError("Unexpected SPACE revision")
        package = {name.split("/", 1)[1]: source.read(name) for name in source.namelist()
                   if name.startswith(f"SPACE-{REVISION}/src/space/") and not name.endswith("/")}
    digest = sha256()
    for name, blob in sorted(package.items()):
        digest.update(name.encode() + b"\0" + sha256(blob).digest())
    if digest.hexdigest() != DIGEST:
        raise ValueError("SPACE package contents changed")
    with ZipFile(target, "x") as output:
        output.comment = REVISION.encode()
        for name, blob in package.items():
            output.writestr(name, blob)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
