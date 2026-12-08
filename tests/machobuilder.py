"""Builds small but valid arm64 Mach-O executables for tests and demos."""

from __future__ import annotations

import struct

from . import mini_asm as a

PAGE = 0x1000
BASE = 0x100000000
HEADER_SIZE = 32


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def uleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


class _ZeroMap(dict):
    def __missing__(self, key):
        return 0


class Asm:
    def __init__(self, addresses: dict[str, int], text_base: int):
        self.addresses = addresses
        self.text_base = text_base
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self._fixups: list[tuple[int, object, str, int]] = []

    def here(self) -> int:
        return self.text_base + 4 * len(self.words)

    def emit(self, *words: int) -> None:
        for word in words:
            self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        self.labels[name] = self.here()

    def resolve(self, name: str) -> int:
        if name in self.labels:
            return self.labels[name]
        return self.addresses[name]

    def _relative(self, encoder, name: str) -> None:
        try:
            target = self.resolve(name)
        except KeyError:
            self._fixups.append((len(self.words), encoder, name, self.here()))
            self.words.append(0)
            return
        self.words.append(encoder(target - self.here()) & 0xFFFFFFFF)

    def finalize(self) -> None:
        for index, encoder, name, pc in self._fixups:
            if name not in self.labels:
                raise KeyError(f"undefined label {name!r}")
            self.words[index] = encoder(self.labels[name] - pc) & 0xFFFFFFFF
        self._fixups.clear()

    def branch(self, name: str) -> None:
        self._relative(a.b, name)

    def branch_if(self, cond: int, name: str) -> None:
        self._relative(lambda offset: a.bcond(cond, offset), name)

    def call(self, name: str) -> None:
        self._relative(a.bl, name)

    def cbz(self, rt: int, name: str, sf: bool = True) -> None:
        self._relative(lambda offset: a.cbz(rt, offset, sf), name)

    def cbnz(self, rt: int, name: str, sf: bool = True) -> None:
        self._relative(lambda offset: a.cbnz(rt, offset, sf), name)

    def address(self, rd: int, name: str) -> None:
        target = self.resolve(name)
        self.emit(a.adrp(rd, target, self.here()))
        self.emit(a.add_imm(rd, rd, target & 0xFFF))

    def movz(self, rd: int, imm: int, shift: int = 0, sf: bool = True) -> None:
        self.emit(a.movz(rd, imm, shift, sf))

    def mov_reg(self, rd: int, rm: int, sf: bool = True) -> None:
        self.emit(a.mov_reg(rd, rm, sf))

    def movk(self, rd: int, imm: int, shift: int = 0, sf: bool = True) -> None:
        self.emit(a.movk(rd, imm, shift, sf))

    def add_reg(self, rd: int, rn: int, rm: int, sf: bool = True) -> None:
        self.emit(a.add_reg(rd, rn, rm, sf))

    def sub_reg(self, rd: int, rn: int, rm: int, sf: bool = True) -> None:
        self.emit(a.sub_reg(rd, rn, rm, sf))

    def mul(self, rd: int, rn: int, rm: int, sf: bool = True) -> None:
        self.emit(a.mul(rd, rn, rm, sf))

    def stp(self, rt: int, rt2: int, rn: int, offset: int = 0, size: int = 8, mode: str = "off") -> None:
        self.emit(a.stp(rt, rt2, rn, offset, size, mode))

    def ldp(self, rt: int, rt2: int, rn: int, offset: int = 0, size: int = 8, mode: str = "off") -> None:
        self.emit(a.ldp(rt, rt2, rn, offset, size, mode))

    def str(self, rt: int, rn: int, offset: int = 0, size: int = 8) -> None:
        self.emit(a.str(rt, rn, offset, size))

    def ldr(self, rt: int, rn: int, offset: int = 0, size: int = 8) -> None:
        self.emit(a.ldr(rt, rn, offset, size))

    def strb(self, rt: int, rn: int, offset: int = 0) -> None:
        self.emit(a.strb(rt, rn, offset))

    def ldrb(self, rt: int, rn: int, offset: int = 0) -> None:
        self.emit(a.ldrb(rt, rn, offset))

    def add_imm(self, rd: int, rn: int, imm: int, sf: bool = True, setflags: bool = False) -> None:
        self.emit(a.add_imm(rd, rn, imm, sf, setflags))

    def sub_imm(self, rd: int, rn: int, imm: int, sf: bool = True, setflags: bool = False) -> None:
        self.emit(a.sub_imm(rd, rn, imm, sf, setflags))

    def cmp_imm(self, rn: int, imm: int, sf: bool = True) -> None:
        self.emit(a.cmp_imm(rn, imm, sf))

    def cmp_reg(self, rn: int, rm: int, sf: bool = True) -> None:
        self.emit(a.cmp_reg(rn, rm, sf))

    def ret(self, rn: int = 30) -> None:
        self.emit(a.ret(rn))

    def import_(self, name: str) -> str:
        return f"stub:{name}"


class MachOBuilder:
    def __init__(self, name: str = "fixture"):
        self.name = name
        self.strings: list[tuple[str, str]] = []
        self.imports: list[str] = []
        self.data: list[tuple[str, bytes]] = []
        self.entry_label = "main"
        self.body = None
        self.chained_fixups = False

    def use_chained_fixups(self) -> "MachOBuilder":
        self.chained_fixups = True
        return self

    def string(self, label: str, text: str) -> None:
        self.strings.append((label, text))

    def import_symbol(self, name: str) -> None:
        if name not in self.imports:
            self.imports.append(name)

    def data_bytes(self, label: str, payload: bytes) -> None:
        self.data.append((label, payload))

    def data_u64(self, label: str, value: int) -> None:
        self.data_bytes(label, struct.pack("<Q", value))

    def program(self, body) -> "MachOBuilder":
        self.body = body
        return self

    def build(self) -> bytes:
        if self.body is None:
            raise ValueError("no program body supplied")
        probe_addresses = _ZeroMap()
        probe = Asm(probe_addresses, 0)
        probe.label(self.entry_label)
        self.body(probe)
        text_words = len(probe.words)

        text_off = 0x400
        text_size = text_words * 4
        cstring_off = text_off + text_size
        cstring_data = bytearray()
        string_offsets: dict[str, int] = {}
        for label, text in self.strings:
            string_offsets[label] = cstring_off + len(cstring_data)
            cstring_data += text.encode("utf-8") + b"\x00"
        stub_off = align(cstring_off + len(cstring_data), 4)
        stub_size = 12 * len(self.imports)
        text_end = stub_off + stub_size
        if text_end > 0x4000:
            raise ValueError("fixture text segment is too large")

        data_off = align(text_end, PAGE)
        slot_off = data_off
        slot_offsets: dict[str, int] = {}
        for index, name in enumerate(self.imports):
            slot_offsets[name] = slot_off + index * 8
        cursor = align(slot_off + 8 * len(self.imports), 8)
        blob_offsets: dict[str, int] = {}
        blobs: list[tuple[str, bytes]] = []
        for label, payload in self.data:
            cursor = align(cursor, 8)
            blob_offsets[label] = cursor
            blobs.append((label, payload))
            cursor += len(payload)
        data_size = align(cursor - data_off, PAGE)

        linkedit_off = data_off + data_size
        symtab_off = linkedit_off
        undefined = list(self.imports)
        symbol_entries: list[tuple[str, int, int, int]] = []
        strtab = bytearray(b"\x00")
        str_offsets: dict[str, int] = {}

        def add_string(name: str) -> int:
            if name in str_offsets:
                return str_offsets[name]
            offset = len(strtab)
            strtab.extend(name.encode() + b"\x00")
            str_offsets[name] = offset
            return offset

        addresses: dict[str, int] = {
            "text": BASE + text_off,
        }
        for label, offset in string_offsets.items():
            addresses[label] = BASE + offset
        for label, offset in blob_offsets.items():
            addresses[label] = BASE + offset
        for index, name in enumerate(self.imports):
            addresses[f"stub:{name}"] = BASE + stub_off + index * 12
            addresses[f"slot:{name}"] = BASE + slot_offsets[name]

        asm = Asm(addresses, BASE + text_off)
        asm.label(self.entry_label)
        self.body(asm)
        asm.finalize()
        if len(asm.words) != text_words:
            raise RuntimeError("program body is not deterministic between passes")

        defined: list[tuple[str, int]] = []
        for label, address in asm.labels.items():
            defined.append((label, address))
        for name, value in defined:
            symbol_entries.append((name, 0x0F, 1, value))
        for name in undefined:
            symbol_entries.append((name, 0x01, 0, 0))

        symtab = bytearray()
        for name, n_type, n_sect, n_value in symbol_entries:
            symtab += struct.pack("<IBBHQ", add_string(name), n_type, n_sect, 0, n_value)
        strtab_off = symtab_off + len(symtab)
        bind_off = strtab_off + len(strtab)
        chain_values: dict[int, int] = {}
        if self.chained_fixups:
            names = list(self.imports)
            name_offsets: dict[str, int] = {}
            symbols_blob = bytearray()
            for name in names:
                name_offsets[name] = len(symbols_blob)
                symbols_blob += name.encode() + b"\x00"
            starts_in_image = struct.pack("<I4I", 4, 0, 0, 20, 0)
            seg_info = struct.pack("<IHHQIH", 24, PAGE, 2, data_off, 0, 1) + struct.pack("<H", 0)
            imports_blob = b"".join(
                struct.pack("<I", 1 | (name_offsets[name] << 9)) for name in names
            )
            symbols_offset = 28 + len(starts_in_image) + len(seg_info) + len(imports_blob)
            bind_blob = bytearray(
                struct.pack(
                    "<7I",
                    0,
                    28,
                    28 + len(starts_in_image) + len(seg_info),
                    symbols_offset,
                    len(names),
                    1,
                    0,
                )
                + starts_in_image
                + seg_info
                + imports_blob
                + symbols_blob
            )
            for index in range(len(names)):
                delta = 2 if index + 1 < len(names) else 0
                value = (1 << 63) | index | (delta << 51)
                chain_values[slot_off + index * 8] = value
        else:
            bind_blob = bytearray()
            for index, name in enumerate(self.imports):
                segment_offset = slot_offsets[name] - data_off
                bind_blob += bytes([0x11, 0x40]) + name.encode() + b"\x00"
                bind_blob += bytes([0x51, 0x72]) + uleb(segment_offset) + bytes([0x90])
            bind_blob += b"\x00"
        linkedit_size = bind_off + len(bind_blob) - linkedit_off

        entry_index = 0
        entryoff = text_off + 4 * entry_index

        text_sections = [
            (b"__text", b"__TEXT", BASE + text_off, text_size, text_off, 2, 0x80000400, 0, 0),
            (b"__cstring", b"__TEXT", BASE + cstring_off, len(cstring_data), cstring_off, 0, 0x2, 0, 0),
            (
                b"__stubs",
                b"__TEXT",
                BASE + stub_off,
                stub_size,
                stub_off,
                2,
                0x80000408,
                0,
                12,
            ),
        ]
        data_sections = []
        if self.imports:
            data_sections.append(
                (
                    b"__la_symbol_ptr",
                    b"__DATA",
                    BASE + slot_off,
                    8 * len(self.imports),
                    slot_off,
                    3,
                    0x6,
                    0,
                    0,
                )
            )
        if blobs:
            first = blob_offsets[blobs[0][0]]
            last_label, last_payload = blobs[-1]
            data_sections.append(
                (
                    b"__data",
                    b"__DATA",
                    BASE + first,
                    blob_offsets[last_label] + len(last_payload) - first,
                    first,
                    3,
                    0,
                    0,
                    0,
                )
            )

        dylib_name = b"/usr/lib/libSystem.B.dylib\x00"
        dylib_cmd_size = align(24 + len(dylib_name), 8)
        load_commands = bytearray()

        def segment(name: bytes, vmaddr: int, vmsize: int, fileoff: int, filesize: int,
                    maxprot: int, initprot: int, sections: list) -> None:
            cmdsize = 72 + 80 * len(sections)
            load_commands.extend(
                struct.pack(
                    "<II16sQQQQiiII",
                    0x19,
                    cmdsize,
                    name,
                    vmaddr,
                    vmsize,
                    fileoff,
                    filesize,
                    maxprot,
                    initprot,
                    len(sections),
                    0,
                )
            )
            for sectname, segname, addr, size, offset, alignment, flags, r1, r2 in sections:
                load_commands.extend(
                    struct.pack(
                        "<16s16sQQIIIIIIII",
                        sectname,
                        segname,
                        addr,
                        size,
                        offset,
                        alignment,
                        0,
                        0,
                        flags,
                        r1,
                        r2,
                        0,
                    )
                )

        segment(b"__PAGEZERO", 0, BASE, 0, 0, 0, 0, [])
        segment(b"__TEXT", BASE, align(text_end, PAGE), 0, text_end, 7, 5, text_sections)
        segment(
            b"__DATA",
            BASE + data_off,
            data_size,
            data_off,
            data_size,
            3,
            3,
            data_sections,
        )
        segment(
            b"__LINKEDIT",
            BASE + linkedit_off,
            align(linkedit_size, PAGE),
            linkedit_off,
            linkedit_size,
            1,
            1,
            [],
        )

        load_commands.extend(
            struct.pack("<IIIIII", 0x2, 24, symtab_off, len(symbol_entries), strtab_off, len(strtab))
        )
        if self.chained_fixups:
            load_commands.extend(struct.pack("<IIII", 0x80000034, 16, bind_off, len(bind_blob)))
        else:
            load_commands.extend(
                struct.pack(
                    "<II10I",
                    0x80000022,
                    48,
                    0,
                    0,
                    bind_off,
                    len(bind_blob),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            )
        load_commands.extend(struct.pack("<IIQQ", 0x80000028, 24, entryoff, 0))
        dylib = bytearray(struct.pack("<IIIIII", 0xC, dylib_cmd_size, 24, 0, 0x10000, 0x10000))
        dylib.extend(dylib_name)
        dylib.extend(bytes(dylib_cmd_size - len(dylib)))
        load_commands.extend(dylib)
        load_commands.extend(struct.pack("<II", 0x1B, 24) + bytes(range(16)))
        load_commands.extend(struct.pack("<IIIIII", 0x32, 24, 2, 0x000C0000, 0x000F0000, 0))

        header_size = HEADER_SIZE + len(load_commands)
        if header_size > text_off:
            raise ValueError("load commands do not fit before the text segment")

        image = bytearray(linkedit_off + linkedit_size)
        struct.pack_into(
            "<IiiIIIII",
            image,
            0,
            0xFEEDFACF,
            0x0100000C,
            0,
            2,
            len(load_commands) and 0,
            0,
            0x00200085,
            0,
        )
        ncmds = 0
        cursor = 0
        while cursor < len(load_commands):
            _, cmdsize = struct.unpack_from("<II", load_commands, cursor)
            ncmds += 1
            cursor += cmdsize
        struct.pack_into("<I", image, 16, ncmds)
        struct.pack_into("<I", image, 20, len(load_commands))
        image[HEADER_SIZE : HEADER_SIZE + len(load_commands)] = load_commands

        words = b"".join(struct.pack("<I", word) for word in asm.words)
        image[text_off : text_off + text_size] = words
        image[cstring_off : cstring_off + len(cstring_data)] = cstring_data
        for index, name in enumerate(self.imports):
            stub_addr = BASE + stub_off + index * 12
            slot_addr = BASE + slot_offsets[name]
            stub = [
                a.adrp(16, slot_addr, stub_addr),
                a.ldr(16, 16, slot_addr & 0xFFF),
                a.br(16),
            ]
            stub_off_bytes = stub_off + index * 12
            image[stub_off_bytes : stub_off_bytes + 12] = b"".join(
                struct.pack("<I", word) for word in stub
            )
        for label, payload in blobs:
            offset = blob_offsets[label]
            image[offset : offset + len(payload)] = payload
        image[symtab_off : symtab_off + len(symtab)] = symtab
        image[strtab_off : strtab_off + len(strtab)] = strtab
        image[bind_off : bind_off + len(bind_blob)] = bind_blob
        for offset, value in chain_values.items():
            struct.pack_into("<Q", image, offset, value)
        return bytes(image)
