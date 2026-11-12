"""Media attachment send/download tests."""
import base64
import os
import struct
import zlib

import pytest

from conftest import create_room, create_room_and_sync, get_event, read_until
from mcp_client import MCPError


def _room(server):
    return create_room_and_sync(server, "Media Room")


def test_send_and_download_file(logged_in, tmp_path):
    alice = logged_in("alice")
    room = _room(alice)

    src = tmp_path / "hello.txt"
    src.write_text("hello from matrix-mcp")

    sent = alice.call_tool("send_file", {"room_id": room, "path": str(src)})
    assert sent["sent"] is True

    event = get_event(alice.user.token, room, sent["event_id"])
    assert event["content"]["msgtype"] == "m.file"
    assert event["content"]["body"] == "hello.txt"

    dest = tmp_path / "downloaded.txt"
    downloaded = alice.call_tool(
        "download_media",
        {"room_id": room, "event_id": sent["event_id"], "save_path": str(dest)},
    )
    assert downloaded["filename"] == "hello.txt"
    assert downloaded["bytes_written"] == len("hello from matrix-mcp")
    assert dest.read_text() == "hello from matrix-mcp"


def test_send_file_with_caption(logged_in, tmp_path):
    alice = logged_in("alice")
    room = _room(alice)

    src = tmp_path / "notes.txt"
    src.write_text("file body")

    sent = alice.call_tool(
        "send_file", {"room_id": room, "path": str(src), "caption": "check this out"}
    )
    event = get_event(alice.user.token, room, sent["event_id"])
    assert event["content"]["body"] == "check this out"
    assert event["content"]["filename"] == "notes.txt"


def test_download_media_of_non_media_event_fails(logged_in, tmp_path):
    alice = logged_in("alice")
    room = _room(alice)
    sent = alice.call_tool("send_message", {"room_id": room, "body": "just text"})

    with pytest.raises(MCPError):
        alice.call_tool(
            "download_media",
            {
                "room_id": room,
                "event_id": sent["event_id"],
                "save_path": str(tmp_path / "whatever"),
            },
        )


# send_file sources other than a local path: base64 data and https URLs.

# Any small, stable https image works; override if this one moves.
IMAGE_URL = os.environ.get(
    "E2E_IMAGE_URL", "https://github.githubassets.com/favicons/favicon.png"
)


def _png(width, height):
    """A valid RGB PNG of the given size, all black."""
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _assert_fails(server, args, needle):
    with pytest.raises(MCPError) as info:
        server.call_tool("send_file", args)
    assert needle in str(info.value), str(info.value)


def test_send_file_base64_png(logged_in, tmp_path):
    alice = logged_in("alice")
    room = _room(alice)
    png = _png(3, 2)

    sent = alice.call_tool(
        "send_file",
        {
            "room_id": room,
            "data_base64": base64.b64encode(png).decode(),
            "filename": "dot.png",
        },
    )
    assert sent["room_id"] == room
    event = get_event(alice.user.token, room, sent["event_id"])
    content = event["content"]
    assert content["msgtype"] == "m.image"
    assert content["body"] == "dot.png"
    assert content["info"]["mimetype"] == "image/png"
    assert (content["info"]["w"], content["info"]["h"]) == (3, 2)

    dest = tmp_path / "back.png"
    alice.call_tool(
        "download_media",
        {"room_id": room, "event_id": sent["event_id"], "save_path": str(dest)},
    )
    assert dest.read_bytes() == png


def test_send_file_base64_sniffs_mime(logged_in):
    alice = logged_in("alice")
    room = _room(alice)
    sent = alice.call_tool(
        "send_file",
        {
            "room_id": room,
            "data_base64": base64.b64encode(_png(1, 1)).decode(),
            "filename": "no-extension",
        },
    )
    content = get_event(alice.user.token, room, sent["event_id"])["content"]
    assert content["msgtype"] == "m.image"
    assert content["info"]["mimetype"] == "image/png"


def test_send_file_https_url(logged_in):
    alice = logged_in("alice")
    room = _room(alice)
    sent = alice.call_tool("send_file", {"room_id": room, "url": IMAGE_URL})
    assert sent["room_id"] == room
    content = get_event(alice.user.token, room, sent["event_id"])["content"]
    assert content["msgtype"] == "m.image"
    assert content["body"] == IMAGE_URL.rsplit("/", 1)[-1]
    assert content["info"]["w"] > 0 and content["info"]["h"] > 0


def test_send_file_bad_base64_fails(logged_in):
    alice = logged_in("alice")
    room = _room(alice)
    _assert_fails(
        alice,
        {"room_id": room, "data_base64": "not base64!!", "filename": "x.bin"},
        "not valid base64",
    )


def test_send_file_base64_without_filename_fails(logged_in):
    alice = logged_in("alice")
    room = _room(alice)
    _assert_fails(
        alice, {"room_id": room, "data_base64": "aGVsbG8="}, "filename is required"
    )


def test_send_file_two_sources_fails(logged_in, tmp_path):
    alice = logged_in("alice")
    room = _room(alice)
    src = tmp_path / "a.txt"
    src.write_text("a")
    _assert_fails(
        alice,
        {"room_id": room, "path": str(src), "url": IMAGE_URL},
        "only one file source",
    )


def test_send_file_no_source_fails(logged_in):
    alice = logged_in("alice")
    room = _room(alice)
    _assert_fails(alice, {"room_id": room}, "one file source is required")


def test_send_file_oversized_fails(logged_in, tmp_path):
    alice = logged_in("alice")
    room = _room(alice)
    big = tmp_path / "big.bin"
    with open(big, "wb") as f:
        f.truncate(20 * 1024 * 1024 + 1)
    _assert_fails(alice, {"room_id": room, "path": str(big)}, "too large")


def test_send_file_http_url_fails(logged_in):
    alice = logged_in("alice")
    room = _room(alice)
    _assert_fails(
        alice, {"room_id": room, "url": "http://example.com/a.png"}, "must use https"
    )


def test_send_file_encrypted_room(logged_in, tmp_path):
    alice = logged_in("alice")
    bob = logged_in("bob")
    room = create_room(alice.user.token, "Encrypted media", invite=[bob.user.user_id], encrypted=True)
    alice.call_tool("sync")
    bob.call_tool("join_room", {"room": room})
    for _ in range(2):
        alice.call_tool("sync")
        bob.call_tool("sync")

    png = _png(4, 4)
    sent = alice.call_tool(
        "send_file",
        {
            "room_id": room,
            "data_base64": base64.b64encode(png).decode(),
            "filename": "secret.png",
        },
    )
    raw = get_event(alice.user.token, room, sent["event_id"])
    assert raw["type"] == "m.room.encrypted"

    msg = read_until(bob, room, lambda m: m.get("body") == "secret.png")
    assert isinstance(msg, dict), f"bob never decrypted the image: {msg}"
    assert msg["msgtype"] == "m.image"
    dest = tmp_path / "secret.png"
    bob.call_tool(
        "download_media",
        {"room_id": room, "event_id": msg["event_id"], "save_path": str(dest)},
    )
    assert dest.read_bytes() == png
