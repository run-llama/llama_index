import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


# HWP 5.0 paragraph text control codes (see the "control characters" table in
# Hancom's HWP 5.0 spec). Extended and inline controls take 8 UTF-16 code units:
# the code, 6 units of control data, and the code again. Char controls take 1.
HWP_MULTI_UNIT_CONTROLS = frozenset((*range(1, 10), 11, 12, *range(14, 24)))
HWP_TAB_CONTROL = 9
HWP_CHAR_CONTROL_TEXT = {10: "\n", 13: "\r", 24: "-", 30: " ", 31: " "}


def decode_hwp_para_text(data: bytes) -> str:
    """Decode an HWPTAG_PARA_TEXT record, skipping inline and extended controls."""
    text = []
    run = bytearray()
    i = 0
    size = len(data) - len(data) % 2
    while i < size:
        code = data[i] | (data[i + 1] << 8)
        if code >= 32:
            run += data[i : i + 2]
            i += 2
            continue

        if run:
            text.append(run.decode("utf-16-le", errors="replace"))
            run = bytearray()
        if code in HWP_MULTI_UNIT_CONTROLS:
            if code == HWP_TAB_CONTROL:
                text.append("\t")
            i += 16
        else:
            text.append(HWP_CHAR_CONTROL_TEXT.get(code, ""))
            i += 2

    if run:
        text.append(run.decode("utf-16-le", errors="replace"))
    return "".join(text)


class HWPReader(BaseReader):
    """
    Hwp Reader. Reads contents from Hwp file.
    Args: None.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.MAX_DECOMPRESSED_SECTION_SIZE = 100 * 1024 * 1024
        self.FILE_HEADER_SECTION = "FileHeader"
        self.HWP_SUMMARY_SECTION = "\x05HwpSummaryInformation"
        self.SECTION_NAME_LENGTH = len("Section")
        self.BODYTEXT_SECTION = "BodyText"
        self.HWP_TEXT_TAGS = [67]

    def load_data(
        self, file: Path, extra_info: Optional[Dict] = None
    ) -> List[Document]:
        """
        Load data and extract table from Hwp file.

        Args:
            file (Path): Path for the Hwp file.


        Returns:
            List[Document].

        """
        import olefile

        load_file = olefile.OleFileIO(file)
        file_dir = load_file.listdir()

        if self.is_valid(file_dir) is False:
            raise Exception("Not Valid HwpFile")

        result_text = self._get_text(load_file, file_dir)
        result = self._text_to_document(text=result_text, extra_info=extra_info)
        return [result]

    def is_valid(self, dirs):
        if [self.FILE_HEADER_SECTION] not in dirs:
            return False

        return [self.HWP_SUMMARY_SECTION] in dirs

    def get_body_sections(self, dirs):
        m = []
        for d in dirs:
            if d[0] == self.BODYTEXT_SECTION:
                m.append(int(d[1][self.SECTION_NAME_LENGTH :]))

        return ["BodyText/Section" + str(x) for x in sorted(m)]

    def _text_to_document(
        self, text: str, extra_info: Optional[Dict] = None
    ) -> Document:
        return Document(text=text, extra_info=extra_info or {})

    def get_text(self):
        return self.text

        # 전체 text 추출

    def _get_text(self, load_file, file_dir):
        sections = self.get_body_sections(file_dir)
        text = ""
        for section in sections:
            text += self.get_text_from_section(load_file, section)
            text += "\n"

        self.text = text
        return self.text

    def is_compressed(self, load_file):
        header = load_file.openstream("FileHeader")
        header_data = header.read()
        return (header_data[36] & 1) == 1

    def get_text_from_section(self, load_file, section):
        bodytext = load_file.openstream(section)
        data = bodytext.read()

        unpacked_data = (
            self._decompress_section(data) if self.is_compressed(load_file) else data
        )
        size = len(unpacked_data)

        i = 0

        text = ""
        while i < size:
            header = struct.unpack_from("<I", unpacked_data, i)[0]
            rec_type = header & 0x3FF
            (header >> 10) & 0x3FF
            rec_len = (header >> 20) & 0xFFF

            if rec_type in self.HWP_TEXT_TAGS:
                rec_data = unpacked_data[i + 4 : i + 4 + rec_len]
                text += decode_hwp_para_text(rec_data)
                text += "\n"

            i += 4 + rec_len

        return text

    def _decompress_section(self, data: bytes) -> bytes:
        decompressor = zlib.decompressobj(-15)
        max_size = self.MAX_DECOMPRESSED_SECTION_SIZE
        unpacked_data = decompressor.decompress(data, max_size + 1)

        if len(unpacked_data) > max_size or decompressor.unconsumed_tail:
            raise ValueError(
                "Decompressed HWP section exceeds maximum allowed size "
                f"({max_size} bytes)."
            )

        remaining_size = max_size + 1 - len(unpacked_data)
        unpacked_data += decompressor.flush(remaining_size)
        if not decompressor.eof:
            raise zlib.error(
                "Compressed HWP section ended before the stream was complete."
            )
        if len(unpacked_data) > max_size:
            raise ValueError(
                "Decompressed HWP section exceeds maximum allowed size "
                f"({max_size} bytes)."
            )

        return unpacked_data
