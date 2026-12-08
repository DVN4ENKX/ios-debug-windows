"""Text disassembly helpers built on the interpreter decoder."""

from __future__ import annotations

import bisect

from .arm64 import decode
from .memory import Memory, MemoryError_


class SymbolTable:
    def __init__(self, symbols: dict[int, str] | None = None):
        self._symbols = dict(symbols or {})
        self._sorted = sorted(self._symbols)

    def add(self, addr: int, name: str) -> None:
        self._symbols[addr] = name
        self._sorted = sorted(self._symbols)

    def lookup(self, addr: int) -> tuple[str, int] | None:
        index = bisect.bisect_right(self._sorted, addr) - 1
        if index < 0:
            return None
        start = self._sorted[index]
        return self._symbols[start], addr - start

    def describe(self, addr: int) -> str:
        found = self.lookup(addr)
        if found is None:
            return f"0x{addr:x}"
        name, delta = found
        if delta == 0:
            return f"{name}"
        if delta < 0x10000:
            return f"{name}+0x{delta:x}"
        return f"0x{addr:x}"


def format_insn(addr: int, text: str, symbols: SymbolTable | None = None, bytes_hex: str = "") -> str:
    line = f"0x{addr:016x}"
    if bytes_hex:
        line += f"  {bytes_hex}"
    line += f"    {text}"
    if symbols is not None:
        for prefix in ("b.", "bl ", "b ", "cbz ", "cbnz ", "tbz ", "tbnz ", "adr ", "adrp "):
            if text.startswith(prefix):
                break
        else:
            prefix = ""
        if prefix:
            tail = text.rsplit(" ", 1)[-1].rstrip(",")
            if tail.startswith(("+", "-")):
                try:
                    relative = int(tail, 0)
                    target = (addr + relative) & 0xFFFFFFFFFFFFFFFF
                    symbol = symbols.describe(target)
                    if symbol != f"0x{target:x}":
                        line += f"    ; {symbol}"
                except ValueError:
                    pass
    return line


def disassemble(
    mem: Memory,
    addr: int,
    count: int = 1,
    symbols: SymbolTable | None = None,
    show_bytes: bool = False,
) -> list[str]:
    lines: list[str] = []
    pc = addr
    for _ in range(count):
        try:
            word = mem.read_u32(pc)
        except MemoryError_:
            lines.append(f"0x{pc:016x}    <unmapped>")
            break
        insn = decode(word, pc)
        raw = word.to_bytes(4, "little").hex() if show_bytes else ""
        lines.append(format_insn(pc, insn.text, symbols, raw))
        pc += 4
    return lines
