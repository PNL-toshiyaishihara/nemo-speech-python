"""Library loading helpers (no models)."""

import ctypes

import pytest

from nemo_speech import _loader
from nemo_speech.capi import ctypes_function_for


def test_missing_symbol_names_the_symbol():
    bind = ctypes_function_for(ctypes.pythonapi)
    with pytest.raises(ImportError, match="does not export nemo_speech_no_such_function"):

        @bind("nemo_speech_no_such_function", [], None)
        def nemo_speech_no_such_function():
            ...


def test_cuda_toolkit_only_for_overridden_library_dirs(monkeypatch, tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    toolkit = tmp_path / "cuda"
    (toolkit / "bin" / "x64").mkdir(parents=True)
    monkeypatch.setenv("CUDA_PATH", str(toolkit))
    # Bundled libraries (a wheel): only their own directory.
    assert _loader._dll_directories(lib, overridden=False) == [lib]
    # NEMO_SPEECH_LIB_PATH (e.g. a local CUDA build): the toolkit too, with
    # CUDA 13's bin\x64.
    assert _loader._dll_directories(lib, overridden=True) == [
        lib,
        toolkit / "bin",
        toolkit / "bin" / "x64",
    ]


@pytest.mark.parametrize(
    "platform, stem, expected",
    [
        ("win32", "nemo_speech_asr_c", ["nemo_speech_asr_c-3.dll", "nemo_speech_asr_c.dll"]),
        ("win32", "nemo_speech_tts", ["nemo_speech_tts.dll"]),
        ("darwin", "nemo_speech_asr_c", ["libnemo_speech_asr_c.3.dylib", "libnemo_speech_asr_c.dylib"]),
        ("darwin", "nemo_speech_tts", ["libnemo_speech_tts.1.dylib", "libnemo_speech_tts.dylib"]),
        ("linux", "nemo_speech_asr_c", ["libnemo_speech_asr_c.so.3", "libnemo_speech_asr_c.so"]),
        ("linux", "nemo_speech_nmt_c", ["libnemo_speech_nmt_c.so.1", "libnemo_speech_nmt_c.so"]),
    ],
)
def test_candidate_names_follow_soversion(monkeypatch, platform, stem, expected):
    monkeypatch.setattr(_loader.sys, "platform", platform)
    assert _loader._candidate_names(stem) == expected
