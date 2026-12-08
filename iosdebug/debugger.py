"""Interactive debugging session: breakpoints, stepping, stack walking."""

from __future__ import annotations

from collections import deque

from .arm64 import BreakpointTrap, CpuError, SystemCall
from .disasm import SymbolTable, disassemble
from .memory import MemoryError_
from .runtime import ProgramExit, Runtime, RuntimeFailure

MASK64 = (1 << 64) - 1

REGISTERS = {
    "x0": 0, "x1": 1, "x2": 2, "x3": 3, "x4": 4, "x5": 5, "x6": 6, "x7": 7,
    "x8": 8, "x9": 9, "x10": 10, "x11": 11, "x12": 12, "x13": 13, "x14": 14,
    "x15": 15, "x16": 16, "x17": 17, "x18": 18, "x19": 19, "x20": 20,
    "x21": 21, "x22": 22, "x23": 23, "x24": 24, "x25": 25, "x26": 26,
    "x27": 27, "x28": 28, "x29": 29, "fp": 29, "x30": 30, "lr": 30,
    "pc": None, "sp": None,
}


class Debugger:
    def __init__(self, runtime: Runtime):
        self.rt = runtime
        self.cpu = runtime.cpu
        self.mem = runtime.mem
        self.symbols = SymbolTable(runtime.image.defined_symbols())
        self._by_name: dict[str, int] = {}
        for address, name in runtime.image.defined_symbols().items():
            self._by_name.setdefault(name, address)
        self.breakpoints: dict[int, str] = {}
        self.watchpoints: dict[int, tuple[int, bytes]] = {}
        self.reason = "loaded"
        self.error: CpuError | RuntimeFailure | None = None
        self.steps = 0
        self.exit_code: int | None = None
        self.trace_enabled = False
        self.trace_log: deque = deque(maxlen=500)

    def set_trace(self, enabled: bool) -> None:
        self.trace_enabled = bool(enabled)
        self.cpu.trace = self._trace if enabled else None

    def _trace(self, cpu, pc: int, insn) -> None:
        self.trace_log.append((pc, insn.text))

    def resolve(self, spec: str) -> int:
        text = spec.strip()
        if not text:
            raise ValueError("empty address expression")
        if text in REGISTERS:
            number = REGISTERS[text]
            if number is None:
                return self.cpu.sp if text == "sp" else self.cpu.pc
            return self.cpu.reg(number)
        if "+" in text:
            head, tail = text.split("+", 1)
            return (self.resolve(head) + int(tail, 0)) & MASK64
        if text in self._by_name:
            return self._by_name[text]
        try:
            return int(text, 0) & MASK64
        except ValueError:
            pass
        lowered = text.lower()
        for name, address in self._by_name.items():
            if name.lower() == lowered:
                return address
        raise ValueError(f"cannot resolve {spec!r} (unknown symbol or register)")

    def add_breakpoint(self, spec: str) -> int:
        address = self.resolve(spec)
        self.breakpoints[address] = self.symbols.describe(address)
        return address

    def remove_breakpoint(self, spec: str) -> int:
        if spec in ("*", "all"):
            self.breakpoints.clear()
            return 0
        address = self.resolve(spec)
        self.breakpoints.pop(address, None)
        return address

    def add_watchpoint(self, spec: str, size: int = 8) -> int:
        address = self.resolve(spec)
        try:
            data = self.mem.read(address, size)
        except MemoryError_:
            data = b""
        self.watchpoints[address] = (size, data)
        return address

    def remove_watchpoint(self, spec: str) -> int:
        address = self.resolve(spec)
        self.watchpoints.pop(address, None)
        return address

    def _check_watchpoints(self):
        for address, (size, previous) in list(self.watchpoints.items()):
            try:
                current = self.mem.read(address, size)
            except MemoryError_:
                continue
            if current != previous:
                self.watchpoints[address] = (size, current)
                return address
        return None

    def step(self, ignore_breakpoint: bool = False) -> str:
        if not ignore_breakpoint and self.cpu.pc in self.breakpoints:
            self.reason = "breakpoint"
            return self.reason
        self.reason = "running"
        try:
            self.cpu.step()
            self.steps += 1
        except SystemCall as exc:
            try:
                self.rt.handle_syscall(exc)
            except ProgramExit as exit_exc:
                self.exit_code = exit_exc.code
                self.reason = "exit"
                return self.reason
            except RuntimeFailure as failure:
                self.error = failure
                self.reason = "error"
                return self.reason
            self.reason = "running"
        except ProgramExit as exc:
            self.exit_code = exc.code
            self.reason = "exit"
            return self.reason
        except BreakpointTrap as exc:
            self.reason = "brk"
            self.error = exc
            return self.reason
        except CpuError as exc:
            self.reason = "error"
            self.error = exc
            return self.reason
        except RuntimeFailure as exc:
            self.reason = "error"
            self.error = exc
            return self.reason
        watch = self._check_watchpoints()
        if watch is not None:
            self.reason = "watchpoint"
            return self.reason
        if self.cpu.pc in self.breakpoints:
            self.reason = "breakpoint"
        return self.reason

    def continue_(self, max_steps: int = 5_000_000) -> str:
        first = True
        for _ in range(max_steps):
            self.step(ignore_breakpoint=first)
            first = False
            if self.reason != "running":
                return self.reason
        self.reason = "limit"
        return self.reason

    def backtrace(self, limit: int = 24) -> list[str]:
        cpu = self.cpu
        frames: list[int] = [cpu.pc]
        lr = cpu.reg(30)
        if lr and lr not in cpu.trampolines:
            frames.append((lr - 4) & MASK64)
        fp = cpu.reg(29)
        seen: set[int] = set()
        while fp and fp not in seen and len(frames) < limit:
            seen.add(fp)
            if not self.mem.is_mapped(fp, 16):
                break
            next_fp = self.mem.read_u64(fp)
            return_address = self.mem.read_u64(fp + 8)
            if return_address and return_address not in cpu.trampolines:
                candidate = (return_address - 4) & MASK64
                if candidate != frames[-1]:
                    frames.append(candidate)
            if next_fp <= fp:
                break
            fp = next_fp
        lines = []
        for index, address in enumerate(frames):
            line = f"#{index}  0x{address:016x}  {self.symbols.describe(address)}"
            if index == 0:
                line += "  (pc)"
            lines.append(line)
        return lines

    def registers_text(self) -> str:
        cpu = self.cpu
        lines = [
            f"pc  0x{cpu.pc:016x}  {self.symbols.describe(cpu.pc)}",
            f"sp  0x{cpu.sp:016x}",
            f"lr  0x{cpu.reg(30):016x}  {self.symbols.describe(cpu.reg(30))}",
            f"fp  0x{cpu.reg(29):016x}",
            f"nzcv  {'N' if cpu.n else '-'}{'Z' if cpu.z else '-'}{'C' if cpu.c else '-'}{'V' if cpu.v else '-'}",
        ]
        rows = []
        for index in range(0, 31, 2):
            left = f"x{index:<2} 0x{cpu.x[index]:016x}"
            if index + 1 < 31:
                right = f"x{index + 1:<2} 0x{cpu.x[index + 1]:016x}"
                rows.append(f"{left}    {right}")
            else:
                rows.append(left)
        return "\n".join(lines + [""] + rows)

    def hexdump(self, address: int, size: int = 128) -> str:
        lines = []
        start = address & ~0xF
        end = address + size
        cursor = start
        while cursor < end:
            try:
                chunk = self.mem.read(cursor, 16)
            except MemoryError_:
                lines.append(f"0x{cursor:016x}  <unmapped>")
                break
            hex_part = " ".join(f"{byte:02x}" for byte in chunk)
            hex_part = f"{hex_part[:23]} {hex_part[23:]}" if len(chunk) == 16 else hex_part
            ascii_part = "".join(chr(byte) if 32 <= byte < 127 else "." for byte in chunk)
            lines.append(f"0x{cursor:016x}  {hex_part:<48} |{ascii_part}|")
            cursor += 16
        return "\n".join(lines)

    def disassemble(self, address: int, count: int = 8, show_bytes: bool = False) -> list[str]:
        return disassemble(self.mem, address, count, self.symbols, show_bytes)

    def describe_stop(self) -> str:
        cpu = self.cpu
        location = f"0x{cpu.pc:016x} {self.symbols.describe(cpu.pc)}"
        if self.reason == "exit":
            return f"program exited with code {self.exit_code}"
        if self.reason == "error" and self.error is not None:
            return f"emulation stopped: {self.error}"
        if self.reason == "breakpoint":
            name = self.breakpoints.get(cpu.pc)
            return f"breakpoint {name or ''} at {location}"
        if self.reason == "watchpoint":
            return f"watchpoint triggered at {location}"
        if self.reason == "brk":
            return f"BRK trap at {location}"
        if self.reason == "limit":
            return "instruction budget exhausted"
        return f"stopped at {location} ({self.reason})"

    def current_instruction(self, count: int = 1) -> list[str]:
        return self.disassemble(self.cpu.pc, count)
