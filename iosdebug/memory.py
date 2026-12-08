"""Sparse page-based address space with per-region permissions."""

from __future__ import annotations

PAGE_SIZE = 0x1000

PERM_R = 0x1
PERM_W = 0x2
PERM_X = 0x4


class MemoryError_(Exception):
    """Base class for address space faults."""


class Unmapped(MemoryError_):
    def __init__(self, addr: int, size: int = 1, access: str = "r"):
        self.addr = addr
        self.size = size
        self.access = access
        super().__init__(f"unmapped memory at 0x{addr:x} ({access}, {size} bytes)")


class PermissionDenied(MemoryError_):
    def __init__(self, addr: int, access: str, perm: int):
        self.addr = addr
        self.access = access
        self.perm = perm
        super().__init__(f"permission denied at 0x{addr:x} ({access}, region perm={perm})")


def parse_perm(spec: str | int) -> int:
    if isinstance(spec, int):
        return spec
    perm = 0
    for ch in spec.lower():
        if ch == "r":
            perm |= PERM_R
        elif ch == "w":
            perm |= PERM_W
        elif ch == "x":
            perm |= PERM_X
        elif ch == "-":
            continue
        else:
            raise ValueError(f"bad permission spec: {spec!r}")
    return perm


def perm_str(perm: int) -> str:
    return "".join(
        ch if perm & bit else "-" for ch, bit in (("r", PERM_R), ("w", PERM_W), ("x", PERM_X))
    )


class Region:
    __slots__ = ("start", "end", "perm", "name", "pages")

    def __init__(self, start: int, end: int, perm: int, name: str):
        self.start = start
        self.end = end
        self.perm = perm
        self.name = name
        self.pages: set[int] = set()

    def __repr__(self) -> str:
        return (
            f"Region(0x{self.start:x}-0x{self.end:x}, {perm_str(self.perm)}, {self.name!r})"
        )


class Memory:
    """Sparse little-endian address space."""

    def __init__(self) -> None:
        self._pages: dict[int, bytearray] = {}
        self._page_region: dict[int, Region] = {}
        self._regions: list[Region] = []

    def map(self, addr: int, size: int, perm: str | int = "rw-", name: str = "") -> Region:
        if size <= 0:
            raise ValueError("region size must be positive")
        start = addr & ~(PAGE_SIZE - 1)
        end = (addr + size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        perm_bits = parse_perm(perm)
        region = Region(start, end, perm_bits, name)
        for page in range(start // PAGE_SIZE, end // PAGE_SIZE):
            existing = self._page_region.get(page)
            if existing is not None and existing.perm == perm_bits and existing.name == name:
                region = existing
                region.end = max(region.end, end)
                region.pages.add(page)
                continue
            self._page_region[page] = region
            region.pages.add(page)
        if region not in self._regions:
            self._regions.append(region)
        self._regions.sort(key=lambda r: r.start)
        return region

    def unmap(self, addr: int, size: int) -> None:
        start = addr & ~(PAGE_SIZE - 1)
        end = (addr + size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        for page in range(start // PAGE_SIZE, end // PAGE_SIZE):
            self._pages.pop(page, None)
            self._page_region.pop(page, None)

    def regions(self) -> list[Region]:
        return list(self._regions)

    def region_at(self, addr: int) -> Region | None:
        return self._page_region.get(addr // PAGE_SIZE)

    def perm_at(self, addr: int) -> int | None:
        region = self.region_at(addr)
        return None if region is None else region.perm

    def protect(self, addr: int, size: int, perm: str | int) -> None:
        perm_bits = parse_perm(perm)
        start = addr & ~(PAGE_SIZE - 1)
        end = (addr + size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        for page in range(start // PAGE_SIZE, end // PAGE_SIZE):
            region = self._page_region.get(page)
            if region is None:
                raise Unmapped(page * PAGE_SIZE, PAGE_SIZE, "protect")
            region.perm = perm_bits

    def is_mapped(self, addr: int, size: int = 1) -> bool:
        if size <= 0:
            return True
        first = addr // PAGE_SIZE
        last = (addr + size - 1) // PAGE_SIZE
        for page in range(first, last + 1):
            if page not in self._page_region:
                return False
        return True

    def _check(self, addr: int, size: int, access: str) -> None:
        need = PERM_R if access == "r" else PERM_W if access == "w" else PERM_X
        first = addr // PAGE_SIZE
        last = (addr + size - 1) // PAGE_SIZE
        for page in range(first, last + 1):
            region = self._page_region.get(page)
            if region is None:
                raise Unmapped(addr, size, access)
            if not region.perm & need:
                raise PermissionDenied(addr, access, region.perm)

    def read(self, addr: int, size: int) -> bytes:
        if size < 0:
            raise ValueError("negative read size")
        if size == 0:
            return b""
        self._check(addr, size, "r")
        page_index = addr // PAGE_SIZE
        offset = addr % PAGE_SIZE
        out = bytearray()
        remaining = size
        while remaining:
            chunk = min(PAGE_SIZE - offset, remaining)
            page = self._pages.get(page_index)
            if page is None:
                out += bytes(chunk)
            else:
                out += page[offset : offset + chunk]
            remaining -= chunk
            page_index += 1
            offset = 0
        return bytes(out)

    def write(self, addr: int, data: bytes | bytearray) -> None:
        size = len(data)
        if size == 0:
            return
        self._check(addr, size, "w")
        page_index = addr // PAGE_SIZE
        offset = addr % PAGE_SIZE
        src = memoryview(data)
        pos = 0
        remaining = size
        while remaining:
            chunk = min(PAGE_SIZE - offset, remaining)
            page = self._pages.get(page_index)
            if page is None:
                page = bytearray(PAGE_SIZE)
                self._pages[page_index] = page
            page[offset : offset + chunk] = src[pos : pos + chunk]
            remaining -= chunk
            pos += chunk
            page_index += 1
            offset = 0

    def read_u8(self, addr: int) -> int:
        return self.read(addr, 1)[0]

    def read_u16(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 2), "little")

    def read_u32(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 4), "little")

    def read_u64(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 8), "little")

    def read_s32(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 4), "little", signed=True)

    def read_s64(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 8), "little", signed=True)

    def write_u8(self, addr: int, value: int) -> None:
        self.write(addr, bytes([value & 0xFF]))

    def write_u16(self, addr: int, value: int) -> None:
        self.write(addr, int(value & 0xFFFF).to_bytes(2, "little"))

    def write_u32(self, addr: int, value: int) -> None:
        self.write(addr, int(value & 0xFFFFFFFF).to_bytes(4, "little"))

    def write_u64(self, addr: int, value: int) -> None:
        self.write(addr, int(value & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"))

    def write_cstr(self, addr: int, text: str) -> None:
        self.write(addr, text.encode("utf-8") + b"\x00")

    def read_cstr(self, addr: int, maxlen: int = 4096) -> str:
        out = bytearray()
        while len(out) < maxlen:
            chunk = self.read(addr + len(out), 1)
            if chunk == b"\x00":
                break
            out += chunk
        return out.decode("utf-8", "replace")

    def find_region(self, name: str) -> Region | None:
        for region in self._regions:
            if region.name == name:
                return region
        return None
