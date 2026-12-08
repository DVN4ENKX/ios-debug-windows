"""Mach-O (arm64) reader: segments, symbols, dyld bindings, chained fixups."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

from .memory import Memory

MH_MAGIC_64 = 0xFEEDFACF
MH_MAGIC = 0xFEEDFACE
FAT_MAGIC = 0xCAFEBABE
FAT_MAGIC_64 = 0xCAFEBABF

LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x2
LC_DYSYMTAB = 0xB
LC_LOAD_DYLIB = 0xC
LC_ID_DYLIB = 0xD
LC_UUID = 0x1B
LC_MAIN = 0x80000028
LC_DYLD_INFO = 0x22
LC_DYLD_INFO_ONLY = 0x80000022
LC_FUNCTION_STARTS = 0x26
LC_DYLD_CHAINED_FIXUPS = 0x80000034
LC_BUILD_VERSION = 0x32
LC_UNIXTHREAD = 0x5
LC_LOAD_DYLINKER = 0xE
LC_SOURCE_VERSION = 0x2A
LC_VERSION_MIN_MACOSX = 0x24
LC_VERSION_MIN_IPHONEOS = 0x25

CPU_TYPE_ARM64 = 0x0100000C
CPU_TYPE_ARM64_32 = 0x0200000C
CPU_TYPE_X86_64 = 0x01000007

PLATFORM_NAMES = {1: "macOS", 2: "iOS", 3: "tvOS", 4: "watchOS", 5: "bridgeOS", 6: "macCatalyst", 7: "iOS simulator", 8: "tvOS simulator", 9: "watchOS simulator"}
FILE_TYPE_NAMES = {1: "object", 2: "execute", 3: "fvmlib", 4: "core", 5: "preload", 6: "dylib", 7: "dylinker", 8: "bundle", 9: "dylib stub", 10: "dSYM", 11: "kext bundle"}

BIND_OPCODE_DONE = 0x00
BIND_OPCODE_SET_DYLIB_ORDINAL_IMM = 0x10
BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB = 0x20
BIND_OPCODE_SET_DYLIB_SPECIAL_IMM = 0x30
BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM = 0x40
BIND_OPCODE_SET_TYPE_IMM = 0x50
BIND_OPCODE_SET_ADDEND_SLEB = 0x60
BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB = 0x70
BIND_OPCODE_ADD_ADDR_ULEB = 0x80
BIND_OPCODE_DO_BIND = 0x90
BIND_OPCODE_DO_BIND_ADD_ADDR_ULEB = 0xA0
BIND_OPCODE_DO_BIND_ADD_ADDR_IMM_SCALED = 0xB0
BIND_OPCODE_DO_BIND_ULEB_TIMES_SKIPPING_ULEB = 0xC0
BIND_OPCODE_THREADED = 0xD0

IMPORT_FORMAT_PTR = {1: "DYLD_CHAINED_IMPORT", 2: "DYLD_CHAINED_IMPORT_ADDEND", 3: "DYLD_CHAINED_IMPORT_ADDEND64"}
POINTER_FORMAT_NAMES = {
    1: "DYLD_CHAINED_PTR_64",
    2: "DYLD_CHAINED_PTR_64_OFFSET",
    3: "DYLD_CHAINED_PTR_32",
    4: "DYLD_CHAINED_PTR_32_CACHE",
    5: "DYLD_CHAINED_PTR_32_FIRMWARE",
    6: "DYLD_CHAINED_PTR_ARM64E",
    7: "DYLD_CHAINED_PTR_ARM64E_USERLAND",
    8: "DYLD_CHAINED_PTR_ARM64E_FIRMWARE",
}


class MachOError(Exception):
    pass


@dataclass
class Section:
    segname: str
    sectname: str
    addr: int
    size: int
    offset: int
    align: int
    flags: int
    data: bytes = b""

    @property
    def end(self) -> int:
        return self.addr + self.size


@dataclass
class Segment:
    name: str
    vmaddr: int
    vmsize: int
    fileoff: int
    filesize: int
    maxprot: int
    initprot: int
    sections: list[Section] = field(default_factory=list)

    @property
    def perm(self) -> str:
        return (
            ("r" if self.initprot & 1 else "-")
            + ("w" if self.initprot & 2 else "-")
            + ("x" if self.initprot & 4 else "-")
        )


@dataclass
class Symbol:
    name: str
    type: int
    sect: int
    desc: int
    value: int

    @property
    def is_import(self) -> bool:
        return (self.type & 0x0E) == 0 and (self.type & 0x01) != 0

    @property
    def is_defined(self) -> bool:
        return (self.type & 0x0E) == 0x0E and self.value != 0


@dataclass
class Binding:
    name: str
    segment: str
    address: int
    addend: int = 0
    library: str = ""

    def __repr__(self) -> str:
        return f"Binding({self.name!r} -> 0x{self.address:x})"


@dataclass
class ChainedFixups:
    pointer_format: int
    page_size: int
    imports_format: int
    imports: list[tuple[str, str, int]]
    symbol_count: int
    page_count: int


def _read_uleb(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise MachOError("truncated ULEB128")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _read_sleb(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    byte = 0
    while True:
        if pos >= len(data):
            raise MachOError("truncated SLEB128")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            break
    if byte & 0x40:
        result -= 1 << shift
    return result, pos


def _cstr(raw: bytes, start: int, limit: int) -> str:
    end = raw.find(b"\x00", start, limit)
    if end < 0:
        end = limit
    return raw[start:end].decode("utf-8", "replace")


class MachOImage:
    """Parsed single-architecture arm64 Mach-O image."""

    def __init__(self, data: bytes, name: str = "<memory>", slice_offset: int = 0):
        self.name = name
        self.slice_offset = slice_offset
        self.raw = data
        self.magic = 0
        self.cputype = 0
        self.cpusubtype = 0
        self.filetype = 0
        self.flags = 0
        self.segments: list[Segment] = []
        self.sections: list[Section] = []
        self.symbols: list[Symbol] = []
        self.dylibs: list[str] = []
        self.uuid = ""
        self.platform = ""
        self.min_os = ""
        self.sdk = ""
        self.entryoff = 0
        self.bindings: list[Binding] = []
        self.rebases: list[tuple[int, int]] = []
        self.function_starts: list[int] = []
        self.chained: ChainedFixups | None = None
        self._parse()

    @classmethod
    def from_path(cls, path: str | Path) -> "MachOImage":
        raw = Path(path).read_bytes()
        return cls.from_bytes(raw, str(path))

    @classmethod
    def from_bytes(cls, raw: bytes, name: str = "<memory>") -> "MachOImage":
        if len(raw) < 8:
            raise MachOError("file is too small to be a Mach-O image")
        magic = struct.unpack_from(">I", raw, 0)[0]
        if magic in (FAT_MAGIC, FAT_MAGIC_64):
            return cls._from_fat(raw, name)
        magic_le = struct.unpack_from("<I", raw, 0)[0]
        if magic_le in (MH_MAGIC_64, MH_MAGIC):
            return cls(raw, name)
        if magic in (MH_MAGIC_64, MH_MAGIC):
            return cls(raw, name)
        raise MachOError(f"not a Mach-O file (magic 0x{magic_le:08x})")

    @classmethod
    def _from_fat(cls, raw: bytes, name: str) -> "MachOImage":
        magic, count = struct.unpack_from(">II", raw, 0)
        offset = 8
        candidates = []
        for _ in range(count):
            if magic == FAT_MAGIC_64:
                cputype, cpusub, off, size, align, _res = struct.unpack_from(">iiQQII", raw, offset)
                offset += 32
            else:
                cputype, cpusub, off, size, align = struct.unpack_from(">iiIII", raw, offset)
                offset += 20
            candidates.append((cputype, off, size))
        chosen = None
        for cputype, off, size in candidates:
            if cputype == CPU_TYPE_ARM64:
                chosen = (cputype, off, size)
                break
        if chosen is None:
            raise MachOError(
                "fat binary contains no arm64 slice (cputypes: "
                + ", ".join(f"0x{c:08x}" for c, _, _ in candidates)
                + ")"
            )
        _, off, size = chosen
        if off + size > len(raw):
            raise MachOError("fat slice points outside the file")
        return cls(raw[off : off + size], name, slice_offset=off)

    def _parse(self) -> None:
        raw = self.raw
        if len(raw) < 32:
            raise MachOError("truncated Mach-O header")
        (
            self.magic,
            self.cputype,
            self.cpusubtype,
            self.filetype,
            ncmds,
            sizeofcmds,
            self.flags,
            _reserved,
        ) = struct.unpack_from("<IiiIIIII", raw, 0)
        if self.magic != MH_MAGIC_64:
            raise MachOError("only 64-bit little-endian Mach-O images are supported")
        if self.cputype != CPU_TYPE_ARM64:
            raise MachOError(
                f"not an arm64 image (cputype 0x{self.cputype:08x}); "
                "arm64_32, armv7 and x86_64 slices are out of scope"
            )
        pos = 32
        linkedit_blobs: list[tuple[int, int, int]] = []
        for _ in range(ncmds):
            if pos + 8 > len(raw):
                raise MachOError("truncated load commands")
            cmd, cmdsize = struct.unpack_from("<II", raw, pos)
            if cmdsize < 8 or pos + cmdsize > len(raw):
                raise MachOError(f"invalid load command size {cmdsize} at {pos}")
            body = raw[pos : pos + cmdsize]
            if cmd == LC_SEGMENT_64:
                self._parse_segment(body, pos)
            elif cmd == LC_SYMTAB:
                self._parse_symtab(body)
            elif cmd in (LC_LOAD_DYLIB, LC_ID_DYLIB):
                self._parse_dylib(body)
            elif cmd == LC_MAIN:
                self.entryoff, _stacksize = struct.unpack_from("<QQ", body, 8)
            elif cmd in (LC_DYLD_INFO, LC_DYLD_INFO_ONLY):
                values = struct.unpack_from("<10I", body, 8)
                names = (
                    "rebase_off",
                    "rebase_size",
                    "bind_off",
                    "bind_size",
                    "weak_bind_off",
                    "weak_bind_size",
                    "lazy_bind_off",
                    "lazy_bind_size",
                    "export_off",
                    "export_size",
                )
                info = dict(zip(names, values))
                for kind in ("bind", "lazy_bind"):
                    if info[f"{kind}_off"] and info[f"{kind}_size"]:
                        blob = raw[info[f"{kind}_off"] : info[f"{kind}_off"] + info[f"{kind}_size"]]
                        self._parse_bind_opcodes(blob, kind)
                if info["rebase_off"] and info["rebase_size"]:
                    blob = raw[info["rebase_off"] : info["rebase_off"] + info["rebase_size"]]
                    self._parse_rebase_opcodes(blob)
            elif cmd == LC_FUNCTION_STARTS:
                dataoff, datasize = struct.unpack_from("<II", body, 8)
                linkedit_blobs.append((LC_FUNCTION_STARTS, dataoff, datasize))
            elif cmd == LC_DYLD_CHAINED_FIXUPS:
                dataoff, datasize = struct.unpack_from("<II", body, 8)
                self._parse_chained_fixups(raw[dataoff : dataoff + datasize])
            elif cmd == LC_UUID:
                self.uuid = body[8:24].hex()
            elif cmd == LC_BUILD_VERSION:
                platform, minos, sdk, _ntools = struct.unpack_from("<IIII", body, 8)
                self.platform = PLATFORM_NAMES.get(platform, f"platform {platform}")
                self.min_os = _version(minos)
                self.sdk = _version(sdk)
            elif cmd == LC_VERSION_MIN_IPHONEOS:
                minos, sdk = struct.unpack_from("<II", body, 8)
                self.platform = "iOS"
                self.min_os = _version(minos)
                self.sdk = _version(sdk)
            elif cmd == LC_VERSION_MIN_MACOSX:
                minos, sdk = struct.unpack_from("<II", body, 8)
                self.platform = "macOS"
                self.min_os = _version(minos)
                self.sdk = _version(sdk)
            pos += cmdsize
        for _, dataoff, datasize in linkedit_blobs:
            if dataoff and datasize:
                self._parse_function_starts(raw[dataoff : dataoff + datasize])
        self.symbols.sort(key=lambda s: s.value)
        self._synthesize_function_names()

    def _parse_segment(self, body: bytes, file_pos: int) -> None:
        (segname, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, _flags) = (
            struct.unpack_from("<16sQQQQiiII", body, 8)
        )
        name = segname.split(b"\x00")[0].decode("ascii", "replace")
        segment = Segment(name, vmaddr, vmsize, fileoff, filesize, maxprot, initprot)
        section_pos = 72
        for _ in range(nsects):
            (
                sectname,
                seg,
                addr,
                size,
                offset,
                align,
                _reloff,
                _nreloc,
                flags,
                _r1,
                _r2,
                _r3,
            ) = struct.unpack_from("<16s16sQQIIIIIIII", body, section_pos)
            section = Section(
                seg.split(b"\x00")[0].decode("ascii", "replace"),
                sectname.split(b"\x00")[0].decode("ascii", "replace"),
                addr,
                size,
                offset,
                align,
                flags,
            )
            if offset and size and offset + size <= len(self.raw):
                section.data = self.raw[offset : offset + size]
            segment.sections.append(section)
            self.sections.append(section)
            section_pos += 80
        self.segments.append(segment)

    def _parse_symtab(self, body: bytes) -> None:
        _cmd, _cmdsize, symoff, nsyms, stroff, strsize = struct.unpack_from("<IIIIII", body, 0)
        if not symoff or not stroff:
            return
        strtab = self.raw[stroff : stroff + strsize]
        for index in range(nsyms):
            offset = symoff + index * 16
            if offset + 16 > len(self.raw):
                break
            n_strx, n_type, n_sect, n_desc, n_value = struct.unpack_from("<IBBHQ", self.raw, offset)
            name = _cstr(strtab, n_strx, len(strtab)) if n_strx < len(strtab) else ""
            if name:
                self.symbols.append(Symbol(name, n_type, n_sect, n_desc, n_value))

    def _parse_dylib(self, body: bytes) -> None:
        _cmd, cmdsize, name_offset = struct.unpack_from("<III", body, 0)
        name = _cstr(body, name_offset, cmdsize)
        if name and name not in self.dylibs:
            self.dylibs.append(name)

    def _segment_for_address(self, address: int) -> Segment | None:
        for segment in self.segments:
            if segment.vmaddr <= address < segment.vmaddr + max(segment.vmsize, 1):
                return segment
        return None

    def _parse_bind_opcodes(self, blob: bytes, kind: str) -> None:
        pos = 0
        ordinal = 0
        symbol = ""
        addend = 0
        segment = None
        offset = 0
        while pos < len(blob):
            byte = blob[pos]
            pos += 1
            opcode = byte & 0xF0
            imm = byte & 0x0F
            if opcode == BIND_OPCODE_DONE:
                if kind == "bind":
                    break
                continue
            if opcode == BIND_OPCODE_SET_DYLIB_ORDINAL_IMM:
                ordinal = imm
            elif opcode == BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB:
                ordinal, pos = _read_uleb(blob, pos)
            elif opcode == BIND_OPCODE_SET_DYLIB_SPECIAL_IMM:
                ordinal = 0 if imm == 0 else imm - 16
            elif opcode == BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM:
                end = blob.find(b"\x00", pos)
                if end < 0:
                    raise MachOError("unterminated symbol name in bind opcodes")
                symbol = blob[pos:end].decode("utf-8", "replace")
                pos = end + 1
            elif opcode == BIND_OPCODE_SET_TYPE_IMM:
                pass
            elif opcode == BIND_OPCODE_SET_ADDEND_SLEB:
                addend, pos = _read_sleb(blob, pos)
            elif opcode == BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB:
                if imm >= len(self.segments):
                    raise MachOError(f"bind opcode references segment {imm}")
                segment = self.segments[imm]
                offset, pos = _read_uleb(blob, pos)
            elif opcode == BIND_OPCODE_ADD_ADDR_ULEB:
                delta, pos = _read_uleb(blob, pos)
                offset += delta
            elif opcode == BIND_OPCODE_DO_BIND:
                self._record_binding(symbol, segment, offset, addend, ordinal)
                offset += 8
            elif opcode == BIND_OPCODE_DO_BIND_ADD_ADDR_ULEB:
                self._record_binding(symbol, segment, offset, addend, ordinal)
                delta, pos = _read_uleb(blob, pos)
                offset += 8 + delta
            elif opcode == BIND_OPCODE_DO_BIND_ADD_ADDR_IMM_SCALED:
                self._record_binding(symbol, segment, offset, addend, ordinal)
                offset += 8 + imm * 8
            elif opcode == BIND_OPCODE_DO_BIND_ULEB_TIMES_SKIPPING_ULEB:
                count, pos = _read_uleb(blob, pos)
                skip, pos = _read_uleb(blob, pos)
                for _ in range(count):
                    self._record_binding(symbol, segment, offset, addend, ordinal)
                    offset += 8 + skip
            elif opcode == BIND_OPCODE_THREADED:
                raise MachOError("threaded bind opcodes are not supported; use chained fixups")
            else:
                raise MachOError(f"unknown bind opcode 0x{byte:02x}")

    def _record_binding(self, symbol: str, segment: Segment | None, offset: int, addend: int, ordinal: int) -> None:
        if segment is None:
            raise MachOError(f"binding for {symbol!r} has no segment")
        library = ""
        if ordinal > 0 and ordinal <= len(self.dylibs):
            library = self.dylibs[ordinal - 1]
        self.bindings.append(Binding(symbol, segment.name, segment.vmaddr + offset, addend, library))

    def _parse_rebase_opcodes(self, blob: bytes) -> None:
        pos = 0
        segment = None
        offset = 0
        while pos < len(blob):
            byte = blob[pos]
            pos += 1
            opcode = byte & 0xF0
            imm = byte & 0x0F
            if opcode == 0x00:
                break
            if opcode == 0x10:
                continue
            if opcode == 0x20:
                if imm >= len(self.segments):
                    raise MachOError("rebase opcode references a bad segment")
                segment = self.segments[imm]
                offset, pos = _read_uleb(blob, pos)
            elif opcode == 0x30:
                delta, pos = _read_uleb(blob, pos)
                offset += delta
            elif opcode == 0x40:
                if segment is not None:
                    self.rebases.append((segment.vmaddr + offset, 0))
                offset += 8
            elif opcode == 0x50:
                if segment is not None:
                    self.rebases.append((segment.vmaddr + offset, 0))
                delta, pos = _read_uleb(blob, pos)
                offset += 8 + delta
            elif opcode == 0x60:
                if segment is not None:
                    self.rebases.append((segment.vmaddr + offset, 0))
                offset += 8 + imm * 8
            elif opcode == 0x70:
                count, pos = _read_uleb(blob, pos)
                skip, pos = _read_uleb(blob, pos)
                for _ in range(count):
                    if segment is not None:
                        self.rebases.append((segment.vmaddr + offset, 0))
                    offset += 8 + skip
            else:
                raise MachOError(f"unknown rebase opcode 0x{byte:02x}")

    def _parse_chained_fixups(self, blob: bytes) -> None:
        if len(blob) < 28:
            raise MachOError("truncated chained fixups header")
        (
            fixups_version,
            starts_offset,
            imports_offset,
            symbols_offset,
            imports_count,
            imports_format,
            symbols_format,
        ) = struct.unpack_from("<7I", blob, 0)
        if fixups_version != 0 or symbols_format != 0:
            raise MachOError("compressed chained fixup symbol tables are not supported")
        symbols = blob[symbols_offset:]
        imports: list[tuple[str, str, int]] = []
        if imports_format == 1:
            for index in range(imports_count):
                value, = struct.unpack_from("<I", blob, imports_offset + index * 4)
                lib_ordinal = value & 0xFF
                name_offset = value >> 9
                imports.append((_cstr(symbols, name_offset, len(symbols)), _ordinal_name(lib_ordinal), 0))
        elif imports_format == 2:
            for index in range(imports_count):
                value, addend = struct.unpack_from("<Ii", blob, imports_offset + index * 8)
                lib_ordinal = value & 0xFF
                name_offset = value >> 9
                imports.append((_cstr(symbols, name_offset, len(symbols)), _ordinal_name(lib_ordinal), addend))
        elif imports_format == 3:
            for index in range(imports_count):
                value, addend = struct.unpack_from("<Qq", blob, imports_offset + index * 16)
                lib_ordinal = value & 0xFFFF
                name_offset = value >> 24
                imports.append((_cstr(symbols, name_offset, len(symbols)), _ordinal_name(lib_ordinal), addend))
        else:
            raise MachOError(f"unknown chained imports format {imports_format}")

        seg_count, = struct.unpack_from("<I", blob, starts_offset)
        seg_offsets = struct.unpack_from(f"<{seg_count}I", blob, starts_offset + 4)
        total_pages = 0
        pointer_format = 0
        page_size = 0
        for seg_index, seg_info_off in enumerate(seg_offsets):
            if seg_info_off == 0:
                continue
            info_off = starts_offset + seg_info_off
            (
                _size,
                page_size,
                pointer_format,
                segment_offset,
                _max_valid,
                page_count,
            ) = struct.unpack_from("<IHHQIH", blob, info_off)
            if seg_index >= len(self.segments):
                raise MachOError("chained fixups reference an unknown segment")
            segment = self.segments[seg_index]
            pages_off = info_off + 22
            page_starts = struct.unpack_from(f"<{page_count}H", blob, pages_off)
            total_pages += page_count
            for page_index, start in enumerate(page_starts):
                if start == 0xFFFF:
                    continue
                if start & 0x8000:
                    overflow_off = info_off + (start & 0x7FFF)
                    values = []
                    while True:
                        value, = struct.unpack_from("<H", blob, overflow_off)
                        overflow_off += 2
                        if value == 0xFFFF:
                            break
                        values.append(value)
                    starts = values
                else:
                    starts = [start]
                for chain_start in starts:
                    self._walk_chain(
                        segment,
                        segment_offset,
                        page_size,
                        pointer_format,
                        segment.vmaddr + page_index * page_size + chain_start,
                        imports,
                    )
        self.chained = ChainedFixups(
            pointer_format,
            page_size,
            imports_format,
            imports,
            imports_count,
            total_pages,
        )

    def _walk_chain(
        self,
        segment: Segment,
        segment_offset: int,
        page_size: int,
        pointer_format: int,
        address: int,
        imports: list[tuple[str, str, int]],
    ) -> None:
        raw = self.raw
        file_offset = address - segment.vmaddr + segment_offset
        stride = 8 if pointer_format in (1, 2, 6, 7) else 4
        guard = 0
        while guard < 1_000_000:
            guard += 1
            if pointer_format == 3:
                value, = struct.unpack_from("<I", raw, file_offset)
                bind, next_delta, target, addend = _decode_ptr32(value)
                if bind:
                    if target >= len(imports):
                        raise MachOError("chained bind ordinal out of range")
                    name, library, extra = imports[target]
                    self.bindings.append(
                        Binding(name, segment.name, address, addend + extra, library)
                    )
                else:
                    self.rebases.append((address, target))
            else:
                value, = struct.unpack_from("<Q", raw, file_offset)
                bind, next_delta, target, addend, ordinal = _decode_ptr64(value, pointer_format)
                if bind:
                    if ordinal >= len(imports):
                        raise MachOError(f"chained bind ordinal {ordinal} out of range")
                    name, library, extra = imports[ordinal]
                    self.bindings.append(
                        Binding(name, segment.name, address, addend + extra, library)
                    )
                else:
                    self.rebases.append((address, target))
            if next_delta == 0:
                return
            address += next_delta * stride
            file_offset += next_delta * stride
        raise MachOError("chained fixup chain does not terminate")

    def _parse_function_starts(self, blob: bytes) -> None:
        if not blob:
            return
        text = next((seg for seg in self.segments if seg.name == "__TEXT"), None)
        base = text.vmaddr if text else 0
        address = base
        pos = 0
        while pos < len(blob) and blob[pos] != 0:
            delta, pos = _read_uleb(blob, pos)
            if delta == 0:
                break
            address += delta
            self.function_starts.append(address)

    def _synthesize_function_names(self) -> None:
        known = {symbol.value for symbol in self.symbols if symbol.is_defined}
        for address in self.function_starts:
            if address not in known:
                self.symbols.append(Symbol(f"sub_{address:x}", 0x0E, 0, 0, address))
                known.add(address)
        self.symbols.sort(key=lambda s: s.value)

    @property
    def image_base(self) -> int:
        for segment in self.segments:
            if segment.name == "__TEXT" and segment.filesize:
                return segment.vmaddr
        mapped = [segment.vmaddr for segment in self.segments if segment.filesize]
        return min(mapped) if mapped else 0

    def resolve_entry(self) -> int:
        if self.entryoff:
            for segment in self.segments:
                if segment.fileoff <= self.entryoff < segment.fileoff + max(segment.filesize, 1):
                    return segment.vmaddr + (self.entryoff - segment.fileoff)
            return self.image_base + self.entryoff
        for symbol in self.symbols:
            if symbol.name in ("_main", "main") and symbol.is_defined:
                return symbol.value
        starts = self.function_starts
        return starts[0] if starts else 0

    def defined_symbols(self) -> dict[int, str]:
        result: dict[int, str] = {}
        for symbol in self.symbols:
            if symbol.is_defined:
                result.setdefault(symbol.value, symbol.name)
        for address in self.function_starts:
            result.setdefault(address, f"sub_{address:x}")
        return result

    def import_names(self) -> list[str]:
        names = {binding.name for binding in self.bindings}
        names.update(symbol.name for symbol in self.symbols if symbol.is_import)
        return sorted(names)

    def section(self, name: str) -> Section | None:
        for section in self.sections:
            if section.sectname == name:
                return section
        return None

    def relocate(self, delta: int) -> None:
        """Slide the whole image, e.g. to give a dylib a non-zero load address."""
        if not delta:
            return
        for segment in self.segments:
            segment.vmaddr += delta
        for section in self.sections:
            section.addr += delta
        for symbol in self.symbols:
            if symbol.value:
                symbol.value += delta
        for binding in self.bindings:
            binding.address += delta
        self.rebases = [
            (address + delta, target + delta if target else 0)
            for address, target in self.rebases
        ]
        self.function_starts = [address + delta for address in self.function_starts]

    def map_into(self, memory: Memory) -> None:
        for segment in self.segments:
            if segment.name == "__PAGEZERO" or segment.vmsize == 0:
                continue
            memory.map(segment.vmaddr, segment.vmsize, "rw-", f"{self.name}:{segment.name}")
            if segment.filesize:
                start = segment.fileoff
                chunk = self.raw[start : start + segment.filesize]
                if chunk:
                    memory.write(segment.vmaddr, chunk)
            memory.protect(segment.vmaddr, segment.vmsize, segment.perm)

    def apply_rebases(self, memory: Memory) -> int:
        base = self.image_base
        relative = bool(self.chained and self.chained.pointer_format in (2, 7))
        for address, target in self.rebases:
            if not memory.is_mapped(address, 8):
                continue
            value = target if target else memory.read_u64(address)
            if relative and target:
                value = base + target
            memory.write_u64(address, value)
        return len(self.rebases)


def _decode_ptr64(value: int, pointer_format: int):
    bind = (value >> 63) & 1
    if pointer_format in (6, 7):
        next_delta = (value >> 51) & 0x7FF
        if bind:
            ordinal = value & 0xFFFF
            addend = (value >> 32) & 0x7FFFF
            addend = sx64(addend, 19)
            return True, next_delta, 0, addend, ordinal
        if pointer_format == 6:
            target = value & ((1 << 32) - 1)
            auth = (value >> 48) & 0x1
            if auth:
                return False, next_delta, target, 0, 0
        target = value & ((1 << 43) - 1)
        return False, next_delta, target, 0, 0
    next_delta = (value >> 51) & 0xFFF
    if bind:
        ordinal = value & 0xFFFFFF
        addend = sx64((value >> 24) & 0xFF, 8)
        return True, next_delta, 0, addend, ordinal
    target = value & ((1 << 36) - 1)
    return False, next_delta, target, 0, 0


def _decode_ptr32(value: int):
    bind = (value >> 31) & 1
    next_delta = (value >> 26) & 0x1F
    if bind:
        ordinal = value & 0xFFFFF
        addend = sx64((value >> 20) & 0x3F, 6)
        return True, next_delta, ordinal, addend
    target = value & 0x3FFFFFF
    return False, next_delta, target, 0


def sx64(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def _ordinal_name(ordinal: int) -> str:
    if ordinal == 0:
        return "self"
    if ordinal == 0xFE:
        return "main executable"
    if ordinal == 0xFF:
        return "flat lookup"
    return f"library #{ordinal}"


def _version(value: int) -> str:
    major = value >> 16
    minor = (value >> 8) & 0xFF
    patch = value & 0xFF
    return f"{major}.{minor}.{patch}"
