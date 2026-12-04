import io
import struct
import zlib

from llama_index.readers.file import HWPReader


class FakeHWPFile:
    def __init__(self, section_data: bytes) -> None:
        self.section_data = section_data

    def openstream(self, section: str) -> io.BytesIO:
        if section == "FileHeader":
            header = bytearray(37)
            header[36] = 1
            return io.BytesIO(header)
        return io.BytesIO(self.section_data)


def raw_deflate(data: bytes) -> bytes:
    compressor = zlib.compressobj(wbits=-15)
    return compressor.compress(data) + compressor.flush()


def para_text_record(units: list) -> bytes:
    """A HWPTAG_PARA_TEXT record from UTF-16 code units and strings, without a BOM."""
    payload = b"".join(
        unit.encode("utf-16-le") if isinstance(unit, str) else struct.pack("<H", unit)
        for unit in units
    )
    return struct.pack("<I", 67 | (len(payload) << 20)) + payload


def eight_unit_control(code: int, ctrl_id: str) -> list:
    # code, four units of control id (stored reversed), two units of data, code
    return [code, ctrl_id[::-1], 0, 0, code]


def test_control_characters_are_not_returned_as_text():
    reader = HWPReader()
    record = para_text_record(
        [
            *eight_unit_control(2, "secd"),
            *eight_unit_control(2, "cold"),
            "보도자료",
            *eight_unit_control(11, "tbl "),
            13,
        ]
    )
    load_file = FakeHWPFile(raw_deflate(record))

    assert reader.get_text_from_section(load_file, "BodyText/Section0") == "보도자료\n"


def test_tab_line_break_and_special_spaces_become_text():
    reader = HWPReader()
    record = para_text_record(
        [
            "항목",
            *eight_unit_control(9, "\x00\x00\x00\x00"),
            *["내용", 10, "다음 줄", 24, "끝", 30, "a", 31, "b", 13],
        ]
    )
    load_file = FakeHWPFile(raw_deflate(record))

    assert (
        reader.get_text_from_section(load_file, "BodyText/Section0")
        == "항목\t내용\n다음 줄-끝 a b\n"
    )


def test_control_data_that_is_not_valid_utf16_does_not_raise():
    reader = HWPReader()
    # A lone surrogate inside the control data used to make UTF-16 decoding fail.
    record = para_text_record([11, 0xD800, 0x6C62, 0x2074, 0, 0, 0, 11, "본문", 13])
    load_file = FakeHWPFile(raw_deflate(record))

    assert reader.get_text_from_section(load_file, "BodyText/Section0") == "본문\n"
