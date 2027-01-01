"""Collect attributed, reusable visual references from Wikimedia Commons."""
import hashlib
import html
import json
import re
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
RETRIES = 5


def _backoff(attempt, retry_after=""):
    delay = min(60, 2 ** attempt)
    if str(retry_after).isdigit():
        delay = max(delay, min(60, int(retry_after)))
    time.sleep(delay)


def _too_busy(text):
    return bool(re.search(r"too busy", str(text), re.I))


def fetch(url, limit=8_000_000):
    request = urllib.request.Request(url, headers={
        "User-Agent": "SimReadyResearch/0.1 (asset reference research)"
    })
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                data = response.read(limit + 1)
            break
        except urllib.error.HTTPError as error:
            busy = error.code == 429
            if not busy and error.code in (500, 502, 503, 504):
                try:
                    busy = _too_busy(error.read(65536).decode("utf8", "replace"))
                except OSError:
                    pass
            if not busy or attempt == RETRIES - 1:
                raise
            _backoff(attempt, (error.headers or {}).get("Retry-After", ""))
    if len(data) > limit:
        raise ValueError("Response exceeds size limit")
    return data


def plain(value):
    return html.unescape(re.sub(r"<[^>]+>", "", str(value))).strip()


def _cache_path(cache, url, suffix):
    if not cache:
        return None
    return cache / (hashlib.sha256(url.encode("utf8")).hexdigest()[:40] + suffix)


def _load(path):
    try:
        return path.read_bytes() if path and path.is_file() else None
    except OSError:
        return None


def _store(path, data):
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        temp.write_bytes(data)
        temp.replace(path)
    except OSError:
        pass


def _search(url, cache):
    path = _cache_path(cache, url, ".json")
    cached = _load(path)
    if cached is not None:
        try:
            return json.loads(cached)
        except ValueError:
            pass
    for attempt in range(RETRIES):
        data = fetch(url)
        try:
            result = json.loads(data)
        except ValueError:
            if not _too_busy(data) or attempt == RETRIES - 1:
                raise
            _backoff(attempt)
            continue
        error = result.get("error")
        if not error:
            break
        info = error.get("info", "Commons API error")
        if not (_too_busy(info) or _too_busy(error.get("code", ""))) or attempt == RETRIES - 1:
            raise ValueError(info)
        _backoff(attempt)
    _store(path, json.dumps(result).encode("utf8"))
    return result


def collect(queries, folder, count=12, cache_dir=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if cache_dir is None:
        cache = folder.resolve().parent / ".commons_cache"
    else:
        cache = Path(cache_dir) if cache_dir else None
    records, seen, errors = [], set(), []
    for query_index, query in enumerate(queries):
        if query_index > 0:
            time.sleep(0.5)
        params = dict(action="query", format="json", generator="search",
                      gsrsearch=query + " filetype:bitmap", gsrnamespace=6,
                      gsrlimit=min(50, count * 3), prop="imageinfo",
                      iiprop="url|size|extmetadata", iiurlwidth=768)
        try:
            result = _search(API + "?" + urllib.parse.urlencode(params), cache)
            pages = result.get("query", {}).get("pages", {}).values()
            for page in sorted(pages, key=lambda p: p.get("index", 9999)):
                if re.search(r"icon|logo|symbol", page.get("title", ""), re.I):
                    continue
                info = (page.get("imageinfo") or [{}])[0]
                meta = info.get("extmetadata", {})
                field = lambda key: plain(meta.get(key, {}).get("value", ""))
                license_name = field("LicenseShortName")
                if not re.fullmatch(r"CC0|Public domain|CC BY(?:-SA)? [1-4]\.0", license_name, re.I):
                    continue
                url = info.get("thumburl", info.get("url", ""))
                if not url.startswith(("https://upload.wikimedia.org/", "https://thumb.wikimedia.org/")) or url in seen:
                    continue
                if info.get("mime") not in (None, "image/jpeg", "image/png"):
                    continue
                try:
                    image_path = _cache_path(cache, url, ".img")
                    data = _load(image_path)
                    if data is None:
                        data = fetch(url)
                        fresh = True
                    else:
                        fresh = False
                    if data[:3] == b"\xff\xd8\xff":
                        ext = ".jpg"
                    elif data[:8] == b"\x89PNG\r\n\x1a\n":
                        ext = ".png"
                    else:
                        continue
                    if fresh:
                        _store(image_path, data)
                    name = f"ref_{len(records):03d}{ext}"
                    (folder / name).write_bytes(data)
                    records.append(dict(file=name, title=page["title"], query=query,
                                        source=info.get("descriptionurl", ""),
                                        license=license_name, author=field("Artist"),
                                        license_url=field("LicenseUrl")))
                    seen.add(url)
                except (OSError, ValueError) as error:
                    errors.append(str(error))
                if len(records) >= count:
                    break
        except (OSError, ValueError) as error:
            errors.append(f"{query}: {error}")
        if len(records) >= count:
            break
    (folder / "index.json").write_text(json.dumps(
        dict(records=records, errors=errors), ensure_ascii=False, indent=2), encoding="utf8")
    return records
