"""The iFaceKit banner as an inline image, so every HTML report stays one self-contained file that works offline."""
import base64
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "banner.webp")
_CACHE = []


def banner_html():
    """<img> tag with the banner embedded as a data URI; an empty string if the file is not there."""
    if not _CACHE:
        try:
            with open(_PATH, "rb") as fh:
                _CACHE.append("data:image/webp;base64," + base64.b64encode(fh.read()).decode("ascii"))
        except OSError:
            _CACHE.append("")
    if not _CACHE[0]:
        return ""
    return ('<img class="ifk-banner" alt="iFaceKit" width="800" height="267" src="' + _CACHE[0] +
            '" style="display:block;width:100%;max-width:520px;height:auto;margin:0 0 6px">')
