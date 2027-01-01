from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from config import MAX_LOG_LINE_BYTES, MAX_PARAMETER_VALUES, MAX_QUERY_LENGTH

METHOD = re.compile(r"[A-Z][A-Z0-9_-]{0,19}")
_REQUEST = re.compile(
    r'"(?P<method>[A-Z][A-Z0-9_-]{0,19}) (?P<target>\S+) HTTP/\d+(?:\.\d+)?"'
    r'(?: \d{3} (?:\d+|-) "(?:\\.|[^"\\])*" "(?P<agent>(?:\\.|[^"\\])*)")?'
)
_STAMP = re.compile(r"\[([^\]]+)\]")
_ESCAPE = re.compile(r'\\(?:x([0-9A-Fa-f]{2})|(["\\]))')
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


@dataclass(frozen=True)
class LogRequest:
    method: str
    path: str
    values: tuple[str, ...]
    user_agent: str | None
    timestamp: str | None


def _quoted(value: str) -> str:
    return "".join(
        "\\" + char if char in {'\\', '"'} else
        f"\\x{ord(char):02x}" if ord(char) < 32 or ord(char) == 127 else char
        for char in value
    )


def format_line(method: str, path: str, query: str, user_agent: str = "-") -> str:
    if not METHOD.fullmatch(method):
        raise ValueError("invalid HTTP method")
    if any(ord(char) <= 32 or ord(char) == 127 for char in path) or "#" in path:
        raise ValueError("path must use URL encoding and omit fragments")
    target = urlsplit(path)
    if not target.path.startswith("/") or target.netloc or target.scheme:
        raise ValueError("path must be an origin-relative request target")
    encoded_query = "&".join(filter(None, (target.query, urlencode({"q": query}))))
    safe_target = quote(
        urlunsplit(("", "", target.path, encoded_query, "")), safe="/?&=%+;:@,$~"
    )
    now = datetime.now(timezone.utc)
    stamp = f"{now.day:02d}/{_MONTHS[now.month - 1]}/{now:%Y:%H:%M:%S} +0000"
    return f'- - - [{stamp}] "{method} {safe_target} HTTP/1.1" 200 - "-" "{_quoted(user_agent)}"'


def append_line(file: Path, line: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line + "\n")


def _timestamp(prefix: str) -> str | None:
    stamp = _STAMP.search(prefix)
    if stamp is None:
        return None
    date = stamp.group(1)
    try:
        month = _MONTHS.index(date[3:6]) + 1
        parsed = datetime.strptime(f"{date[:3]}{month:02d}{date[6:]}", "%d/%m/%Y:%H:%M:%S %z")
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, ValueError):
        return None


def _unquoted(value: str) -> str:
    return _ESCAPE.sub(lambda match: chr(int(match[1], 16)) if match[1] else match[2], value)


def parse_line(line: str) -> LogRequest | None:
    if len(line.encode("utf-8")) > MAX_LOG_LINE_BYTES:
        return None
    match = _REQUEST.search(line)
    if not match:
        return None
    try:
        target = urlsplit(match["target"])
        values = tuple(
            value for _, value in parse_qsl(target.query, max_num_fields=MAX_PARAMETER_VALUES)
            if value.strip()
        )
    except ValueError:
        return None
    if not values or any(len(value) > MAX_QUERY_LENGTH for value in values):
        return None
    agent = match["agent"]
    return LogRequest(
        match["method"], target.path, values,
        None if agent in (None, "-") else _unquoted(agent), _timestamp(line[:match.start()]),
    )
