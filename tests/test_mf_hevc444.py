"""Tests for Windows Media Foundation HEVC 4:4:4 decoder (`mfdecode.py`)."""
from __future__ import annotations

import re

import pytest

from isharescreen.proxy.media import mfdecode


def _split_annexb(data: bytes) -> list[bytes]:
    parts = re.split(rb"\x00\x00\x00?\x01", data)
    return [p for p in parts if p]


def test_mfdecode_imports_cleanly():
    assert hasattr(mfdecode, "MFHevcDecoder")
    assert hasattr(mfdecode, "available")


def test_mfdecode_decodes_embedded_hevc444_sample():
    if not mfdecode.available():
        pytest.skip("HEVCVideoExtension MFT + D3D11 AYUV not available on this host")

    nalus = _split_annexb(mfdecode._HEVC444_SAMPLE)
    vps, sps, pps, idr = nalus[0], nalus[1], nalus[2], nalus[3]

    published: list[int] = []
    dec = mfdecode.MFHevcDecoder(num_tiles=1, on_frame_published=published.append)
    try:
        dec.set_params(vps, sps, {0: pps})
        # Feed IDR twice (first triggers stream-change negotiation to AYUV), then flush.
        dec.feed_nalu(idr, 0)
        dec.feed_nalu(idr, 0)
        if not published:
            dec.flush()

        frame = dec.get_frame(0)
        assert frame is not None
        assert frame.width == 64
        assert frame.height == 64
        assert frame.is_yuv444 is True
        assert frame.v is not None
        assert len(frame.y) == 64 * 64
        assert len(frame.u) == 64 * 64
        assert len(frame.v) == 64 * 64
        assert dec.hw_accel == "mf-d3d11"
        assert dec.good_counts[0] >= 1
    finally:
        dec.close()
