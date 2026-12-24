import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from fsspec.implementations.memory import MemoryFileSystem

from llama_index.readers.file import VideoAudioReader


@pytest.fixture
def model(monkeypatch):
    whisper = Mock()
    monkeypatch.setitem(sys.modules, "whisper", whisper)
    return whisper.load_model.return_value


def test_mp4_preserves_sibling_mp3(tmp_path, model, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"video")
    sibling = video.with_suffix(".mp3")
    sibling.write_bytes(b"existing recording")
    pydub = Mock()
    audio = Mock()
    audio.export.side_effect = lambda path, format: Path(path).write_bytes(b"export")
    pydub.AudioSegment.from_file.return_value.split_to_mono.return_value = [audio]
    monkeypatch.setitem(sys.modules, "pydub", pydub)
    model.transcribe.return_value = {"text": "hello"}

    docs = VideoAudioReader().load_data(video, extra_info={"speaker": "Jo"})

    assert sibling.read_bytes() == b"existing recording"
    model.transcribe.assert_called_once_with(str(video))
    assert docs[0].text == "hello"
    assert docs[0].metadata == {"speaker": "Jo"}


@pytest.mark.parametrize("fail", [False, True])
def test_remote_media_cleanup(model, fail):
    fs = MemoryFileSystem()
    file = Path("/clips/example.mp3")
    fs.pipe(str(file), b"remote content")

    def transcribe(path):
        assert Path(path).read_bytes() == b"remote content"
        if fail:
            raise RuntimeError("transcription failed")
        return {"text": "hello"}

    model.transcribe.side_effect = transcribe
    reader = VideoAudioReader()
    if fail:
        with pytest.raises(RuntimeError, match="transcription failed"):
            reader.load_data(file, fs=fs)
    else:
        assert reader.load_data(file, fs=fs)[0].text == "hello"
    assert not Path(model.transcribe.call_args.args[0]).exists()
