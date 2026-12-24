"""
Video audio parser.

Contains parsers for mp3, mp4 files.

"""

from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, cast
import logging
from fsspec import AbstractFileSystem

from llama_index.core.readers.base import BaseReader
from llama_index.core.readers.file.base import is_default_fs
from llama_index.core.schema import Document

logger = logging.getLogger(__name__)


class VideoAudioReader(BaseReader):
    """
    Video audio parser.

    Extract text from transcript of video/audio files.

    """

    def __init__(self, *args: Any, model_version: str = "base", **kwargs: Any) -> None:
        """Init parser."""
        super().__init__(*args, **kwargs)
        self._model_version = model_version

        try:
            import whisper
        except ImportError:
            raise ImportError(
                "Please install OpenAI whisper model "
                "'pip install git+https://github.com/openai/whisper.git' "
                "to use the model"
            )

        model = whisper.load_model(self._model_version)

        self.parser_config = {"model": model}

    def load_data(
        self,
        file: Path,
        extra_info: Optional[Dict] = None,
        fs: Optional[AbstractFileSystem] = None,
    ) -> List[Document]:
        """Parse file."""
        import whisper

        model = cast(whisper.Whisper, self.parser_config["model"])
        # Whisper decodes both audio and video directly from a local path.
        if fs is None or is_default_fs(fs):
            result = model.transcribe(str(file))
        else:
            with TemporaryDirectory() as directory:
                local_file = Path(directory) / f"media{file.suffix}"
                with fs.open(str(file), "rb") as source, local_file.open("wb") as dest:
                    copyfileobj(source, dest)
                result = model.transcribe(str(local_file))

        transcript = result["text"]

        return [Document(text=transcript, metadata=extra_info or {})]
