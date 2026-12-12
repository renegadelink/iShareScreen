"""Media Foundation-native HEVC 4:4:4 decoder (Windows) — a drop-in for `HevcDecoder`.

Why this exists: on Windows, FFmpeg 8.1.1's `d3d11va` hwaccel lacks the HEVC
RExt DXVA GUIDs, so `libav` rejects HEVC 4:4:4 and falls back to slow software
decode — even on GPUs like Qualcomm Adreno whose silicon supports HEVC RExt
4:4:4. Windows' own `HEVCVideoExtension` MFT (`IMFTransform` + D3D11
`IMFDXGIDeviceManager`) *does* negotiate HEVC 4:4:4 hardware decode and outputs
`AYUV` (8-bit 4:4:4) in a GPU-backed `IMFDXGIBuffer`.

One shared MFT session decodes all tiles' NALUs in arrival order (matching
`HevcDecoder` and `VTHevcDecoder` for cross-tile POC references). Sample times
tag each input NALU with `(seq, tile_idx)` so emitted frames route back to
their originating tile. Windows-only; import-guarded via `available()`.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .nalu import IDR_RANGE
from .quality_gate import FrameQualityGate
from .tiles import TileFrame

log = logging.getLogger(__name__)

_IS_WIN32 = sys.platform == "win32"
_MF_DEBUG = os.environ.get("ISS_MF_DEBUG") == "1"

# 64x64 HEVC Main 4:4:4 8-bit IDR Annex-B sample (same probe sample as hwcaps).
_HEVC444_SAMPLE = bytes.fromhex(
    "0000000140010c01ffff0408000003009e280000030000baba0240000000014201"
    "010408000003009e280000030000ba90041020b2dd25261734040000030004003d"
    "090020000000014401c070306011200000012801ade0d117ffd39173238b80"
)

if _IS_WIN32:
    from ctypes import wintypes

    _ole32 = ctypes.OleDLL("ole32")
    _mfplat = ctypes.WinDLL("mfplat")
    _d3d11 = ctypes.WinDLL("d3d11")

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_uuid(cls, u: str) -> "_GUID":
            g = uuid.UUID(u)
            d4 = (ctypes.c_ubyte * 8).from_buffer_copy(g.bytes[8:])
            return cls(g.time_low, g.time_mid, g.time_hi_version, d4)

        def to_str(self) -> str:
            b = bytes([
                (self.Data1 >> 24) & 0xFF, (self.Data1 >> 16) & 0xFF,
                (self.Data1 >> 8) & 0xFF, self.Data1 & 0xFF,
                (self.Data2 >> 8) & 0xFF, self.Data2 & 0xFF,
                (self.Data3 >> 8) & 0xFF, self.Data3 & 0xFF,
                *self.Data4,
            ])
            return str(uuid.UUID(bytes=b))

    def _fourcc_guid(fourcc: str) -> _GUID:
        val = int.from_bytes(fourcc.encode("ascii"), "little")
        return _GUID(
            val, 0x0000, 0x0010,
            (ctypes.c_ubyte * 8)(0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71),
        )

    class _D3D11_TEXTURE2D_DESC(ctypes.Structure):
        _fields_ = [
            ("Width", wintypes.UINT),
            ("Height", wintypes.UINT),
            ("MipLevels", wintypes.UINT),
            ("ArraySize", wintypes.UINT),
            ("Format", wintypes.UINT),
            ("SampleCount", wintypes.UINT),
            ("SampleQuality", wintypes.UINT),
            ("Usage", wintypes.UINT),
            ("BindFlags", wintypes.UINT),
            ("CPUAccessFlags", wintypes.UINT),
            ("MiscFlags", wintypes.UINT),
        ]

    class _D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
        _fields_ = [
            ("pData", ctypes.c_void_p),
            ("RowPitch", wintypes.UINT),
            ("DepthPitch", wintypes.UINT),
        ]

    class _MFT_OUTPUT_DATA_BUFFER(ctypes.Structure):
        _fields_ = [
            ("dwStreamID", wintypes.DWORD),
            ("pSample", ctypes.c_void_p),
            ("dwStatus", wintypes.DWORD),
            ("pEvents", ctypes.c_void_p),
        ]

    class _MFT_OUTPUT_STREAM_INFO(ctypes.Structure):
        _fields_ = [
            ("dwFlags", wintypes.DWORD),
            ("cbSize", wintypes.DWORD),
            ("cbAlignment", wintypes.DWORD),
        ]

    _mfplat.MFTEnumEx.argtypes = [
        _GUID, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)), ctypes.POINTER(wintypes.UINT),
    ]
    _mfplat.MFTEnumEx.restype = ctypes.HRESULT

    _MFT_CATEGORY_VIDEO_DECODER = _GUID.from_uuid("d6c02d4b-6833-45b4-971a-05a4b04bab91")
    _IID_IMFTransform = _GUID.from_uuid("bf94c121-5b05-4e6f-8000-ba598961414d")
    _IID_ID3D10Multithread = _GUID.from_uuid("9B7E4E00-342C-4106-A19F-4F2704F689F0")
    _IID_IMFDXGIBuffer = _GUID.from_uuid("e7174cfa-1c9e-48b1-8866-626226bfc258")
    _IID_ID3D11Texture2D = _GUID.from_uuid("6f15aaf2-d208-4e89-9ab4-489535d34f9c")
    _MFT_FRIENDLY_NAME = _GUID.from_uuid("314ffbae-5b41-4c95-9c19-4e7d586face3")
    _MF_TRANSFORM_ASYNC = _GUID.from_uuid("f81a699a-649a-497d-8f73-29f7cedd6246")
    _MF_TRANSFORM_ASYNC_UNLOCK = _GUID.from_uuid("e5666d6b-3422-4eb6-a421-da7db1f8e207")
    _MF_LOW_LATENCY = _GUID.from_uuid("9c27891a-edf7-4bc9-97ef-5ad524bf231d")
    _MF_MT_MAJOR_TYPE = _GUID.from_uuid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
    _MF_MT_SUBTYPE = _GUID.from_uuid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
    _MF_MT_FRAME_SIZE = _GUID.from_uuid("1652c33d-d6b2-4012-b834-72030849a37d")
    _MFMediaType_Video = _GUID.from_uuid("73646976-0000-0010-8000-00AA00389B71")
    _SUBTYPE_HEVC = _fourcc_guid("HEVC")
    _SUBTYPE_AYUV = _fourcc_guid("AYUV")
    _SUBTYPE_AYUV_STR = _SUBTYPE_AYUV.to_str()

    _MF_VERSION = 0x00020070
    _MFT_ENUM_FLAG_ALL = 0x3F
    _MFT_MESSAGE_COMMAND_DRAIN = 0x00000001
    _MFT_MESSAGE_SET_D3D_MANAGER = 0x00000002
    _MFT_MESSAGE_NOTIFY_BEGIN_STREAMING = 0x10000000
    _MFT_MESSAGE_NOTIFY_START_OF_STREAM = 0x10000003
    _MFT_OUTPUT_STREAM_PROVIDES_SAMPLES = 0x100
    _HR_STREAM_CHANGE = -1072861855   # 0xC00D6D61
    _HR_NEED_MORE_INPUT = -1072861838  # 0xC00D6D72
    _D3D11_CREATE_DEVICE_VIDEO_SUPPORT = 0x800
    _D3D_DRIVER_TYPE_HARDWARE = 1
    _D3D11_SDK_VERSION = 7
    _D3D11_USAGE_STAGING = 3
    _D3D11_CPU_ACCESS_READ = 0x20000
    _D3D11_MAP_READ = 1
    _DXGI_FORMAT_AYUV = 100

    def _com_call(ptr: ctypes.c_void_p, idx: int, restype, *argtypes):
        vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[idx])

    def _release(ptr: Optional[ctypes.c_void_p]) -> None:
        if ptr and ptr.value:
            _com_call(ptr, 2, wintypes.ULONG)(ptr)
            ptr.value = None

    def _co_init() -> None:
        try:
            _ole32.CoInitializeEx(None, 0)
        except OSError:
            pass  # RPC_E_CHANGED_MODE if thread is already STA

    def _get_attr_string(attr_ptr: ctypes.c_void_p, guid: _GUID) -> Optional[str]:
        length = wintypes.UINT()
        try:
            _com_call(attr_ptr, 11, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(wintypes.UINT))(
                attr_ptr, ctypes.byref(guid), ctypes.byref(length)
            )
        except OSError:
            return None
        buf = ctypes.create_unicode_buffer(length.value + 1)
        _com_call(
            attr_ptr, 12, ctypes.HRESULT,
            ctypes.POINTER(_GUID), wintypes.LPWSTR, wintypes.UINT, ctypes.POINTER(wintypes.UINT),
        )(attr_ptr, ctypes.byref(guid), buf, length.value + 1, None)
        return buf.value

    def _get_attr_guid(attr_ptr: ctypes.c_void_p, guid: _GUID) -> Optional[_GUID]:
        val = _GUID()
        try:
            _com_call(attr_ptr, 10, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID))(
                attr_ptr, ctypes.byref(guid), ctypes.byref(val)
            )
            return val
        except OSError:
            return None

    def _get_attr_uint32(attr_ptr: ctypes.c_void_p, guid: _GUID) -> Optional[int]:
        val = wintypes.UINT()
        try:
            _com_call(attr_ptr, 7, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(wintypes.UINT))(
                attr_ptr, ctypes.byref(guid), ctypes.byref(val)
            )
            return val.value
        except OSError:
            return None


class _MFContext:
    """Owns the D3D11 device, IMFDXGIDeviceManager, and HEVCVideoExtension MFT."""

    def __init__(self) -> None:
        _co_init()
        _mfplat.MFStartup(_MF_VERSION, 0)
        self.d3d_dev = ctypes.c_void_p()
        self.d3d_ctx = ctypes.c_void_p()
        self.dev_mgr = ctypes.c_void_p()
        self.mft = ctypes.c_void_p()
        self.provides_samples = False
        self.out_cb_size = 0
        self._staging: Optional[ctypes.c_void_p] = None
        self._staging_key: Optional[tuple[int, int, int]] = None
        self._init_d3d11()
        self._init_mft()

    def _init_d3d11(self) -> None:
        hr = _d3d11.D3D11CreateDevice(
            None, _D3D_DRIVER_TYPE_HARDWARE, None, _D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
            None, 0, _D3D11_SDK_VERSION,
            ctypes.byref(self.d3d_dev), None, ctypes.byref(self.d3d_ctx),
        )
        if hr < 0 or not self.d3d_dev.value:
            raise RuntimeError(f"D3D11CreateDevice failed: 0x{hr & 0xFFFFFFFF:08x}")
        mt = ctypes.c_void_p()
        try:
            _com_call(self.d3d_dev, 0, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                self.d3d_dev, ctypes.byref(_IID_ID3D10Multithread), ctypes.byref(mt)
            )
            _com_call(mt, 3, wintypes.BOOL, wintypes.BOOL)(mt, True)
        finally:
            _release(mt)

        reset_token = wintypes.UINT()
        _mfplat.MFCreateDXGIDeviceManager(ctypes.byref(reset_token), ctypes.byref(self.dev_mgr))
        _com_call(self.dev_mgr, 7, ctypes.HRESULT, ctypes.c_void_p, wintypes.UINT)(
            self.dev_mgr, self.d3d_dev, reset_token.value
        )

    def _init_mft(self) -> None:
        activates = ctypes.POINTER(ctypes.c_void_p)()
        count = wintypes.UINT()
        _mfplat.MFTEnumEx(
            _MFT_CATEGORY_VIDEO_DECODER, _MFT_ENUM_FLAG_ALL,
            None, None, ctypes.byref(activates), ctypes.byref(count),
        )
        try:
            for i in range(count.value):
                act = ctypes.c_void_p(activates[i])
                try:
                    if not self.mft.value and _get_attr_string(act, _MFT_FRIENDLY_NAME) == "HEVCVideoExtension":
                        _com_call(act, 33, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                            act, ctypes.byref(_IID_IMFTransform), ctypes.byref(self.mft)
                        )
                finally:
                    _release(act)
        finally:
            if activates:
                _ole32.CoTaskMemFree(activates)

        if not self.mft.value:
            raise RuntimeError("HEVCVideoExtension MFT not found")

        attrs = ctypes.c_void_p()
        try:
            _com_call(self.mft, 8, ctypes.HRESULT, ctypes.POINTER(ctypes.c_void_p))(self.mft, ctypes.byref(attrs))
            if attrs.value:
                if _get_attr_uint32(attrs, _MF_TRANSFORM_ASYNC):
                    _com_call(attrs, 21, ctypes.HRESULT, ctypes.POINTER(_GUID), wintypes.UINT)(
                        attrs, ctypes.byref(_MF_TRANSFORM_ASYNC_UNLOCK), 1
                    )
                try:
                    _com_call(attrs, 21, ctypes.HRESULT, ctypes.POINTER(_GUID), wintypes.UINT)(
                        attrs, ctypes.byref(_MF_LOW_LATENCY), 1
                    )
                except OSError:
                    pass
        except OSError:
            pass
        finally:
            _release(attrs)

        _com_call(self.mft, 23, ctypes.HRESULT, wintypes.UINT, ctypes.c_void_p)(
            self.mft, _MFT_MESSAGE_SET_D3D_MANAGER, self.dev_mgr
        )

        in_mt = ctypes.c_void_p()
        _mfplat.MFCreateMediaType(ctypes.byref(in_mt))
        try:
            _com_call(in_mt, 24, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID))(
                in_mt, ctypes.byref(_MF_MT_MAJOR_TYPE), ctypes.byref(_MFMediaType_Video)
            )
            _com_call(in_mt, 24, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID))(
                in_mt, ctypes.byref(_MF_MT_SUBTYPE), ctypes.byref(_SUBTYPE_HEVC)
            )
            _com_call(in_mt, 22, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.c_uint64)(
                in_mt, ctypes.byref(_MF_MT_FRAME_SIZE), (64 << 32) | 64
            )
            _com_call(self.mft, 15, ctypes.HRESULT, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)(
                self.mft, 0, in_mt, 0
            )
        finally:
            _release(in_mt)

        self._negotiate_output_type(prefer_ayuv=False)
        self._refresh_stream_info()
        _com_call(self.mft, 23, ctypes.HRESULT, wintypes.UINT, ctypes.c_void_p)(
            self.mft, _MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, None
        )
        _com_call(self.mft, 23, ctypes.HRESULT, wintypes.UINT, ctypes.c_void_p)(
            self.mft, _MFT_MESSAGE_NOTIFY_START_OF_STREAM, None
        )

    def _negotiate_output_type(self, *, prefer_ayuv: bool = True) -> None:
        first_omt: Optional[ctypes.c_void_p] = None
        chosen: Optional[ctypes.c_void_p] = None
        idx = 0
        try:
            while True:
                omt = ctypes.c_void_p()
                try:
                    _com_call(
                        self.mft, 14, ctypes.HRESULT,
                        wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
                    )(self.mft, 0, idx, ctypes.byref(omt))
                except OSError:
                    break
                sub = _get_attr_guid(omt, _MF_MT_SUBTYPE)
                if prefer_ayuv and sub and sub.to_str() == _SUBTYPE_AYUV_STR and chosen is None:
                    chosen = omt
                elif first_omt is None:
                    first_omt = omt
                else:
                    _release(omt)
                idx += 1
            target = chosen if chosen is not None else first_omt
            if target is not None:
                _com_call(self.mft, 16, ctypes.HRESULT, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)(
                    self.mft, 0, target, 0
                )
        finally:
            if chosen is not None:
                _release(chosen)
            if first_omt is not None:
                _release(first_omt)

    def _refresh_stream_info(self) -> None:
        osi = _MFT_OUTPUT_STREAM_INFO()
        _com_call(self.mft, 7, ctypes.HRESULT, wintypes.DWORD, ctypes.POINTER(_MFT_OUTPUT_STREAM_INFO))(
            self.mft, 0, ctypes.byref(osi)
        )
        self.provides_samples = bool(osi.dwFlags & _MFT_OUTPUT_STREAM_PROVIDES_SAMPLES)
        self.out_cb_size = osi.cbSize

    def feed_sample(self, payload: bytes, pts: int) -> None:
        sample = ctypes.c_void_p()
        buf = ctypes.c_void_p()
        _mfplat.MFCreateSample(ctypes.byref(sample))
        _mfplat.MFCreateMemoryBuffer(len(payload), ctypes.byref(buf))
        try:
            ptr = ctypes.c_void_p()
            _com_call(
                buf, 3, ctypes.HRESULT,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
            )(buf, ctypes.byref(ptr), None, None)
            ctypes.memmove(ptr, payload, len(payload))
            _com_call(buf, 4, ctypes.HRESULT)(buf)
            _com_call(buf, 6, ctypes.HRESULT, wintypes.DWORD)(buf, len(payload))
            _com_call(sample, 42, ctypes.HRESULT, ctypes.c_void_p)(sample, buf)
            _com_call(sample, 36, ctypes.HRESULT, ctypes.c_int64)(sample, pts)
            _com_call(self.mft, 24, ctypes.HRESULT, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)(
                self.mft, 0, sample, 0
            )
        finally:
            _release(buf)
            _release(sample)

    def drain(self) -> None:
        _com_call(self.mft, 23, ctypes.HRESULT, wintypes.UINT, ctypes.c_void_p)(
            self.mft, _MFT_MESSAGE_COMMAND_DRAIN, None
        )

    def pull_output(self) -> tuple[int, Optional[ctypes.c_void_p]]:
        """Call ProcessOutput; returns `(hr, pSample)` (caller must `_release(pSample)`)."""
        out_sample = ctypes.c_void_p()
        if not self.provides_samples:
            _mfplat.MFCreateSample(ctypes.byref(out_sample))
            if self.out_cb_size > 0:
                obuf = ctypes.c_void_p()
                _mfplat.MFCreateMemoryBuffer(self.out_cb_size, ctypes.byref(obuf))
                _com_call(out_sample, 42, ctypes.HRESULT, ctypes.c_void_p)(out_sample, obuf)
                _release(obuf)
        odb = _MFT_OUTPUT_DATA_BUFFER(0, None if self.provides_samples else out_sample, 0, None)
        status = wintypes.DWORD()
        hr = _com_call(
            self.mft, 25, ctypes.c_int32,
            wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_MFT_OUTPUT_DATA_BUFFER), ctypes.POINTER(wintypes.DWORD),
        )(self.mft, 0, 1, ctypes.byref(odb), ctypes.byref(status))
        if hr == _HR_STREAM_CHANGE:
            if out_sample.value:
                _release(out_sample)
            self._negotiate_output_type(prefer_ayuv=True)
            self._refresh_stream_info()
            return hr, None
        if hr < 0 or not odb.pSample:
            if out_sample.value:
                _release(out_sample)
            return hr, None
        return 0, ctypes.c_void_p(odb.pSample)

    def sample_pts(self, sample: ctypes.c_void_p) -> Optional[int]:
        t = ctypes.c_int64()
        try:
            _com_call(sample, 35, ctypes.HRESULT, ctypes.POINTER(ctypes.c_int64))(sample, ctypes.byref(t))
            return t.value
        except OSError:
            return None

    def read_ayuv_tile(self, sample: ctypes.c_void_p) -> Optional[TileFrame]:
        """Extract `AYUV` (DXGI_FORMAT_AYUV=100) from an `IMFSample` into planar `TileFrame`."""
        ob = ctypes.c_void_p()
        _com_call(sample, 40, ctypes.HRESULT, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p))(
            sample, 0, ctypes.byref(ob)
        )
        try:
            dxgi_buf = ctypes.c_void_p()
            try:
                _com_call(ob, 0, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                    ob, ctypes.byref(_IID_IMFDXGIBuffer), ctypes.byref(dxgi_buf)
                )
            except OSError:
                return None
            src_tex = ctypes.c_void_p()
            subidx = wintypes.UINT()
            try:
                _com_call(dxgi_buf, 3, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                    dxgi_buf, ctypes.byref(_IID_ID3D11Texture2D), ctypes.byref(src_tex)
                )
                _com_call(dxgi_buf, 4, ctypes.HRESULT, ctypes.POINTER(wintypes.UINT))(
                    dxgi_buf, ctypes.byref(subidx)
                )
            finally:
                _release(dxgi_buf)
            try:
                desc = _D3D11_TEXTURE2D_DESC()
                _com_call(src_tex, 10, None, ctypes.POINTER(_D3D11_TEXTURE2D_DESC))(src_tex, ctypes.byref(desc))
                if desc.Format != _DXGI_FORMAT_AYUV:
                    return None
                w, h = desc.Width, desc.Height
                key = (w, h, desc.Format)
                if self._staging_key != key:
                    _release(self._staging)
                    sdesc = _D3D11_TEXTURE2D_DESC(
                        w, h, 1, 1, desc.Format, 1, 0,
                        _D3D11_USAGE_STAGING, 0, _D3D11_CPU_ACCESS_READ, 0,
                    )
                    staging = ctypes.c_void_p()
                    _com_call(
                        self.d3d_dev, 5, ctypes.HRESULT,
                        ctypes.POINTER(_D3D11_TEXTURE2D_DESC), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                    )(self.d3d_dev, ctypes.byref(sdesc), None, ctypes.byref(staging))
                    self._staging = staging
                    self._staging_key = key

                _com_call(
                    self.d3d_ctx, 46, None,
                    ctypes.c_void_p, wintypes.UINT, wintypes.UINT, wintypes.UINT, wintypes.UINT,
                    ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p,
                )(self.d3d_ctx, self._staging, 0, 0, 0, 0, src_tex, subidx.value, None)

                mapped = _D3D11_MAPPED_SUBRESOURCE()
                _com_call(
                    self.d3d_ctx, 14, ctypes.HRESULT,
                    ctypes.c_void_p, wintypes.UINT, wintypes.UINT, wintypes.UINT,
                    ctypes.POINTER(_D3D11_MAPPED_SUBRESOURCE),
                )(self.d3d_ctx, self._staging, 0, _D3D11_MAP_READ, 0, ctypes.byref(mapped))
                try:
                    raw = (ctypes.c_ubyte * (mapped.RowPitch * h)).from_address(mapped.pData)
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, mapped.RowPitch)[:, : w * 4].reshape(h, w, 4)
                    # DXGI_FORMAT_AYUV memory layout is [V, U, Y, A].
                    v_bytes = np.ascontiguousarray(arr[:, :, 0]).tobytes()
                    u_bytes = np.ascontiguousarray(arr[:, :, 1]).tobytes()
                    y_bytes = np.ascontiguousarray(arr[:, :, 2]).tobytes()
                finally:
                    _com_call(self.d3d_ctx, 15, None, ctypes.c_void_p, wintypes.UINT)(self.d3d_ctx, self._staging, 0)
            finally:
                _release(src_tex)
        finally:
            _release(ob)

        return TileFrame(
            y=y_bytes, u=u_bytes, v=v_bytes,
            width=w, height=h, y_stride=w, uv_stride=w,
            chroma_width=w, chroma_height=h,
        )

    def close(self) -> None:
        _release(self._staging)
        self._staging = None
        self._staging_key = None
        _release(self.mft)
        _release(self.dev_mgr)
        _release(self.d3d_ctx)
        _release(self.d3d_dev)
        try:
            _mfplat.MFShutdown()
        except Exception:
            pass


_avail_cache: Optional[bool] = None


def available() -> bool:
    """True iff Windows `HEVCVideoExtension` MFT + D3D11 decodes HEVC 4:4:4 to `AYUV`."""
    global _avail_cache
    if _avail_cache is not None:
        return _avail_cache
    if not _IS_WIN32 or os.environ.get("ISS_MF_HEVC444") == "0":
        _avail_cache = False
        return False
    ctx = None
    try:
        ctx = _MFContext()
        ctx.feed_sample(_HEVC444_SAMPLE, 0)
        ctx.drain()
        ok = False
        for _ in range(5):
            hr, sample = ctx.pull_output()
            if hr == _HR_STREAM_CHANGE:
                continue
            if hr == _HR_NEED_MORE_INPUT:
                ctx.feed_sample(_HEVC444_SAMPLE, 1)
                ctx.drain()
                continue
            if hr == 0 and sample is not None:
                try:
                    ok = ctx.read_ayuv_tile(sample) is not None
                finally:
                    _release(sample)
                break
            break
        _avail_cache = ok
        log.info("hevc444 probe (mf-d3d11): %s", "HW-decoded AYUV" if ok else "unavailable")
    except Exception as e:
        log.info("hevc444 probe (mf-d3d11): unavailable (%s)", e)
        _avail_cache = False
    finally:
        if ctx is not None:
            ctx.close()
    return _avail_cache


@dataclass(slots=True)
class _MFSlot:
    frame: Optional[TileFrame] = None
    seq: int = 0
    good_count: int = 0
    last_evaluated_count: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class MFHevcDecoder:
    """Native Windows Media Foundation HEVC 4:4:4 decoder (`HEVCVideoExtension` + D3D11)."""

    def __init__(
        self,
        num_tiles: int,
        *,
        prefer_hwaccel: bool = True,
        enable_quality_gate: bool = True,
        on_frame_published: Optional[Callable[[int], None]] = None,
    ) -> None:
        if not _IS_WIN32:
            raise RuntimeError("MFHevcDecoder is Windows-only")
        if num_tiles <= 0:
            raise ValueError("num_tiles must be positive")
        self.num_tiles = num_tiles
        self._on_frame_published = on_frame_published
        self._tiles = [_MFSlot() for _ in range(num_tiles)]
        self.last_clean_donl: list = [None] * num_tiles
        self.nalu_counts_per_tile: list = [{} for _ in range(num_tiles)]
        self._gate = FrameQualityGate(num_tiles)
        self._rps_tracker = None
        self._hw_name = "mf-d3d11"

        self._ctx: Optional[_MFContext] = None
        self._param_prefix: bytes = b""
        self._need_params: bool = False
        self._seq = 0
        self._pts_map: dict[int, tuple[int, int]] = {}
        self._feed_total = 0
        self._decode_latency_ms: float = 0.0
        self._decode_errors = 0
        self._last_err_fir_t = 0.0
        self._seen_fmt = False
        self._lock = threading.Lock()

    def set_params(self, vps: bytes, sps: bytes, all_pps: dict) -> None:
        psets = [bytes(vps), bytes(sps)] + [bytes(p) for p in (all_pps or {}).values()]
        self._param_prefix = b"".join(b"\x00\x00\x00\x01" + p for p in psets if p)
        with self._lock:
            if self._ctx is not None:
                self._ctx.close()
            self._ctx = _MFContext()
            self._pts_map.clear()
            self._need_params = True
            log.info("MFHevcDecoder: Media Foundation D3D11 session ready (%d tiles)", self.num_tiles)

    def feed_burst(self, tile_nalu_cache: dict) -> None:
        if not tile_nalu_cache:
            return
        max_burst = max((len(v) for v in tile_nalu_cache.values()), default=0)
        for idx in range(max_burst):
            for ti in sorted(tile_nalu_cache):
                nalus = tile_nalu_cache[ti]
                if idx < len(nalus):
                    self.feed_nalu(nalus[idx], ti)

    def feed_nalu(self, nalu: bytes, tile_idx: int, donl: Optional[int] = None) -> None:
        if not nalu:
            return
        t = (nalu[0] >> 1) & 0x3F
        if 0 <= tile_idx < self.num_tiles:
            b = self.nalu_counts_per_tile[tile_idx]
            b[t] = b.get(t, 0) + 1
        if t in IDR_RANGE:
            for ti in range(self.num_tiles):
                self._gate.mark_idr_observed(ti)
        if t >= 32:
            return

        with self._lock:
            ctx = self._ctx
            if ctx is None:
                return
            _co_init()
            raw = nalu if isinstance(nalu, bytes) else bytes(nalu)
            if self._need_params or t in IDR_RANGE:
                payload = self._param_prefix + b"\x00\x00\x00\x01" + raw
                self._need_params = False
            else:
                payload = b"\x00\x00\x00\x01" + raw

            self._seq += 1
            pts = self._seq
            self._pts_map[pts] = (tile_idx, pts)
            if len(self._pts_map) > 4000:
                cutoff = pts - 2000
                self._pts_map = {k: v for k, v in self._pts_map.items() if k >= cutoff}

            self._feed_total += 1
            t0 = time.monotonic()
            try:
                ctx.feed_sample(payload, pts)
            except Exception as e:
                self._decode_errors += 1
                now = time.monotonic()
                if 0 <= tile_idx < self.num_tiles and now - self._last_err_fir_t >= 0.5:
                    self._last_err_fir_t = now
                    self._gate.mark_decode_error(tile_idx)
                if _MF_DEBUG:
                    log.debug("MF feed_sample failed (tile %d): %s", tile_idx, e)
                return

            saw_stream_change = self._drain_outputs_locked(
                ctx, fallback_tile=tile_idx, fallback_seq=pts, t0=t0
            )
            if saw_stream_change and not self._seen_fmt:
                # HEVCVideoExtension drops the initial IDR while switching
                # output format from NV12 -> AYUV on the first STREAM_CHANGE.
                try:
                    ctx.feed_sample(payload, pts)
                    self._drain_outputs_locked(
                        ctx, fallback_tile=tile_idx, fallback_seq=pts, t0=t0
                    )
                except Exception as e:
                    if _MF_DEBUG:
                        log.debug("MF re-feed after stream change failed: %s", e)

    def _drain_outputs_locked(
        self, ctx: _MFContext, *, fallback_tile: int, fallback_seq: int, t0: float
    ) -> bool:
        saw_stream_change = False
        for _ in range(4):
            hr, sample = ctx.pull_output()
            if _MF_DEBUG and self._feed_total <= 30:
                log.info("MFdbg pull_output feed=%d hr=0x%08x sample=%s",
                         self._feed_total, hr & 0xFFFFFFFF, bool(sample))
            if hr == _HR_STREAM_CHANGE:
                saw_stream_change = True
                continue
            if hr != 0 or sample is None:
                break
            try:
                pts = ctx.sample_pts(sample)
                ti, seq = self._pts_map.pop(pts, (fallback_tile, fallback_seq)) if pts is not None else (fallback_tile, fallback_seq)
                tile = ctx.read_ayuv_tile(sample)
                if _MF_DEBUG and tile is None:
                    log.info("MFdbg read_ayuv_tile returned None (feed=%d)", self._feed_total)
            finally:
                _release(sample)
            if tile is None or not (0 <= ti < self.num_tiles):
                continue
            if not self._seen_fmt:
                self._seen_fmt = True
                log.info("MFHevcDecoder output: AYUV->yuv444p %dx%d", tile.width, tile.height)
            slot = self._tiles[ti]
            with slot.lock:
                if seq < slot.seq:
                    continue
                slot.frame = tile
                slot.seq = seq
                slot.good_count += 1
            dt_ms = (time.monotonic() - t0) * 1000.0
            self._decode_latency_ms = 0.1 * dt_ms + 0.9 * self._decode_latency_ms
            self._gate.mark_clean(ti)
            if self._on_frame_published is not None:
                try:
                    self._on_frame_published(ti)
                except Exception as e:
                    log.debug("on_frame_published raised: %s", e)
        return saw_stream_change

    def get_frame(self, tile_idx: int) -> Optional[TileFrame]:
        slot = self._tiles[tile_idx]
        with slot.lock:
            frame = slot.frame
            count = slot.good_count
            if frame is None or count <= slot.last_evaluated_count:
                return None
            slot.last_evaluated_count = count
            return frame

    def consume_fir_request(self) -> set:
        return self._gate.consume_fir_request()

    def tile_state(self, tile_idx: int):
        return self._gate.tile_state(tile_idx)

    @property
    def hw_accel(self) -> Optional[str]:
        return self._hw_name

    @property
    def good_counts(self) -> list:
        return [t.good_count for t in self._tiles]

    @property
    def clean_counts(self) -> list:
        return [t.good_count for t in self._tiles]

    @property
    def bad_tiles(self) -> set:
        return self._gate.bad_tiles

    @property
    def decode_latency_ms(self) -> float:
        return self._decode_latency_ms

    @property
    def decode_queue_depth(self) -> int:
        return 0

    @property
    def decode_queue_cap(self) -> int:
        return 0

    @property
    def decode_queue_drops(self) -> int:
        return 0

    def flush(self) -> None:
        """Drain any buffered frames from the MFT and publish them."""
        with self._lock:
            ctx = self._ctx
            if ctx is None:
                return
            _co_init()
            ctx.drain()
            self._drain_outputs_locked(ctx, fallback_tile=0, fallback_seq=self._seq, t0=time.monotonic())

    def start(self) -> None:
        pass

    def restart(self) -> None:
        pass

    def close(self) -> None:
        with self._lock:
            if self._ctx is not None:
                self._ctx.close()
                self._ctx = None


__all__ = ["MFHevcDecoder", "available"]
