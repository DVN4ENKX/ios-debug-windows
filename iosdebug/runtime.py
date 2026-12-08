"""Load a Mach-O image into the ARM64 core and provide runtime services."""

from __future__ import annotations

import sys

from .arm64 import BreakpointTrap, CPU, CpuError, SystemCall
from .macho import MachOImage
from .memory import Memory, MemoryError_
from .shims import default_shims, normalize

TRAMPOLINE_BASE = 0x00000DEAD0000000
STACK_TOP = 0x00007FF000000000
STACK_SIZE = 0x00800000
HEAP_BASE = 0x0000010800000000
HEAP_SIZE = 0x04000000
EXIT_SHIM = "__iosdebug_exit"


class RuntimeFailure(Exception):
    """Raised when the image cannot run or hits an unsupported import."""


class ProgramExit(Exception):
    def __init__(self, code: int):
        self.code = code & 0xFF
        super().__init__(f"exit({self.code})")


class Runtime:
    def __init__(
        self,
        image: MachOImage,
        args: list[str] | None = None,
        shims: dict[str, object] | None = None,
        stdout=None,
        stderr=None,
    ):
        self.image = image
        self.args = list(args) if args else [image.name]
        self.mem = Memory()
        self.cpu = CPU(self.mem)
        self.stdout = stdout if stdout is not None else sys.stdout
        self.stderr = stderr if stderr is not None else sys.stderr
        self.shims = {normalize(name): handler for name, handler in (shims or default_shims()).items()}
        self.exit_code: int | None = None
        self.ticks = 0
        self.heap_top = HEAP_BASE
        self.heap_limit = HEAP_BASE + HEAP_SIZE
        self.trampolines: dict[str, int] = {}
        self.imports: list[str] = []
        self.current_import = ""
        self.unsupported_imports: list[str] = []
        self.entry = 0
        self._random_state = 0x2545F491
        self._dispatch: dict[str, object] = {}
        self.load()

    def load(self) -> None:
        if self.image.image_base == 0 and self.image.filetype in (6, 8):
            self.image.relocate(0x100000000)
        self.image.map_into(self.mem)
        self.image.apply_rebases(self.mem)
        self.mem.map(HEAP_BASE, HEAP_SIZE, "rw-", "heap")
        entry = self.image.resolve_entry()
        if not entry:
            raise RuntimeFailure("cannot determine the entry point (no LC_MAIN and no _main symbol)")
        self.entry = entry
        self._install_trampolines()
        self._install_stack()
        self.cpu.pc = entry & 0xFFFFFFFFFFFFFFFF

    def _install_trampolines(self) -> None:
        names: list[str] = []
        for binding in self.image.bindings:
            if binding.name and binding.name not in names:
                names.append(binding.name)
        for symbol in self.image.symbols:
            if symbol.is_import and symbol.name and symbol.name not in names:
                names.append(symbol.name)
        if EXIT_SHIM not in names:
            names.append(EXIT_SHIM)
        self.imports = [name for name in names if name != EXIT_SHIM]
        self.mem.map(TRAMPOLINE_BASE, max(len(names) * 8, 16), "r-x", "trampolines")
        for index, name in enumerate(names):
            address = TRAMPOLINE_BASE + index * 8
            self.trampolines[name] = address
            self.cpu.trampolines[address] = name
            self._dispatch[name] = self._make_dispatch(name)
        self.cpu.shims = self._dispatch
        for binding in self.image.bindings:
            slot = self.trampolines.get(binding.name)
            if slot is None:
                continue
            if self.mem.is_mapped(binding.address, 8):
                self.mem.write_u64(binding.address, slot)

    def _make_dispatch(self, name: str):
        def dispatch(_cpu) -> int | None:
            return self.call_import(name)

        return dispatch

    def _install_stack(self) -> None:
        base = STACK_TOP - STACK_SIZE
        self.mem.map(base, STACK_SIZE, "rw-", "stack")
        sp = STACK_TOP - 0x100
        pointers: list[int] = []
        for argument in reversed(self.args):
            data = argument.encode("utf-8") + b"\x00"
            sp -= len(data)
            self.mem.write(sp, data)
            pointers.append(sp)
        pointers.reverse()
        sp &= ~0xF
        argv = sp - 8 * (len(pointers) + 1)
        for index, pointer in enumerate(pointers):
            self.mem.write_u64(argv + index * 8, pointer)
        self.mem.write_u64(argv + len(pointers) * 8, 0)
        sp = argv - 8
        self.mem.write_u64(sp, 0)
        envp = sp
        sp &= ~0xF
        self.cpu.sp = sp
        self.cpu.set_reg(0, len(self.args))
        self.cpu.set_reg(1, argv)
        self.cpu.set_reg(2, envp)
        self.cpu.set_reg(3, 0)
        self.cpu.set_reg(30, self.trampolines[EXIT_SHIM])

    def call_import(self, name: str) -> int | None:
        if name == EXIT_SHIM:
            raise ProgramExit(self.cpu.x[0] & 0xFF)
        self.current_import = name
        handler = self.shims.get(normalize(name))
        if handler is None:
            raise RuntimeFailure(
                f"import '{name}' is not implemented by the emulator runtime "
                f"(bound from {self._library_of(name) or 'an unknown library'})"
            )
        return handler(self)

    def _library_of(self, name: str) -> str:
        for binding in self.image.bindings:
            if binding.name == name:
                return binding.library
        return ""

    def arg(self, index: int) -> int:
        if index < 8:
            return self.cpu.x[index]
        return self.mem.read_u64(self.cpu.sp + (index - 8) * 8)

    def cstr(self, address: int) -> str:
        if address == 0:
            return "(null)"
        return self.mem.read_cstr(address)

    def write_stdout(self, data: str | bytes) -> None:
        if isinstance(data, bytes):
            try:
                self.stdout.write(data.decode("utf-8", "replace"))
            except Exception:
                pass
        else:
            try:
                self.stdout.write(data)
            except Exception:
                pass
        try:
            self.stdout.flush()
        except Exception:
            pass

    def write_stderr(self, data: str | bytes) -> None:
        text = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
        try:
            self.stderr.write(text)
            self.stderr.flush()
        except Exception:
            pass

    def exit(self, code: int = 0) -> None:
        raise ProgramExit(code)

    def fail(self, message: str) -> None:
        raise RuntimeFailure(f"{message} (while calling {self.current_import or 'runtime'})")

    def allocate(self, size: int, zero: bool = False) -> int:
        if size <= 0:
            size = 1
        if size > self.heap_limit - self.heap_top:
            raise RuntimeFailure(f"heap exhausted while allocating {size} bytes")
        address = self.heap_top
        self.heap_top = (self.heap_top + size + 15) & ~0xF
        if zero:
            self.mem.write(address, bytes(size))
        return address

    def next_random(self) -> int:
        state = self._random_state
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        self._random_state = state & 0xFFFFFFFF
        return self._random_state

    def handle_syscall(self, exc: SystemCall) -> None:
        number = self.cpu.x[16]
        if number == 1:
            raise ProgramExit(self.cpu.x[0] & 0xFF)
        if number == 4:
            fd = self.cpu.x[0]
            buf = self.cpu.x[1]
            count = self.cpu.x[2]
            try:
                data = self.mem.read(buf, count)
            except MemoryError_ as error:
                self.cpu.set_reg(0, 0xFFFFFFFFFFFFFFFF)
                raise RuntimeFailure(f"write syscall: {error}") from error
            self.write_stdout(data) if fd != 2 else self.write_stderr(data)
            self.cpu.set_reg(0, count)
            return
        if number == 3:
            self.cpu.set_reg(0, 0)
            return
        if number == 20:
            self.cpu.set_reg(0, 4242)
            return
        raise RuntimeFailure(
            f"Darwin syscall #{number} at pc=0x{exc.pc:x} is not emulated "
            "(only exit/write/read/getpid are implemented)"
        )

    def run(self, limit: int = 20_000_000) -> str:
        self.cpu.trace = None
        for _ in range(limit):
            try:
                self.cpu.step()
            except SystemCall as exc:
                self.handle_syscall(exc)
            except ProgramExit as exc:
                self.exit_code = exc.code
                return "exit"
            except BreakpointTrap:
                return "breakpoint"
            except CpuError:
                raise
        return "limit"

    def close(self) -> None:
        try:
            self.stdout.flush()
        except Exception:
            pass


def run_image(path: str, args: list[str] | None = None, stdout=None, stderr=None, limit: int = 20_000_000):
    image = MachOImage.from_path(path)
    runtime = Runtime(image, args=args, stdout=stdout, stderr=stderr)
    reason = runtime.run(limit)
    return runtime, reason
