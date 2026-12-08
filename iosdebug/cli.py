"""Command line interface: inspect images and debug them interactively."""

from __future__ import annotations

import argparse
import sys

from .debugger import Debugger
from .disasm import SymbolTable
from .macho import FILE_TYPE_NAMES, MachOError, MachOImage
from .runtime import Runtime, RuntimeFailure


def _fmt_size(value: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.0f} B"


def load_image(path: str) -> MachOImage:
    try:
        return MachOImage.from_path(path)
    except FileNotFoundError:
        print(f"файл не найден: {path}", file=sys.stderr)
        raise SystemExit(2)
    except MachOError as exc:
        print(f"не удалось разобрать Mach-O: {exc}", file=sys.stderr)
        raise SystemExit(2)


def cmd_info(args: argparse.Namespace) -> int:
    image = load_image(args.binary)
    print(f"Файл:        {args.binary}")
    print(f"Архитектура: arm64 (cputype 0x{image.cputype:08x}, subtype 0x{image.cpusubtype:08x})")
    print(f"Тип:         {FILE_TYPE_NAMES.get(image.filetype, image.filetype)}")
    if image.platform:
        print(f"Платформа:   {image.platform} {image.min_os} (SDK {image.sdk or '?'})")
    if image.uuid:
        print(f"UUID:        {image.uuid}")
    print(f"База образа: 0x{image.image_base:016x}")
    entry = image.resolve_entry()
    symbols = SymbolTable(image.defined_symbols())
    print(f"Точка входа: 0x{entry:016x}  {symbols.describe(entry)}")
    print(f"Сегментов:   {len(image.segments)}, секций: {len(image.sections)}")
    print(f"Импортов:    {len(image.import_names())}, символов: {len(image.symbols)}")
    if image.chained:
        print(
            f"Fixups:      chained (pointer format {image.chained.pointer_format}, "
            f"{len(image.bindings)} bind, {len(image.rebases)} rebase)"
        )
    elif image.bindings or image.rebases:
        print(f"Fixups:      dyld info ({len(image.bindings)} bind, {len(image.rebases)} rebase)")
    else:
        print("Fixups:      нет")
    if image.dylibs:
        print("\nСвязанные библиотеки:")
        for library in image.dylibs:
            print(f"  {library}")
    print("\nСегменты:")
    print(f"  {'имя':<12} {'vmaddr':>18} {'vmsize':>10} {'файл':>10}  права")
    for segment in image.segments:
        print(
            f"  {segment.name:<12} 0x{segment.vmaddr:016x} {_fmt_size(segment.vmsize):>10} "
            f"{_fmt_size(segment.filesize):>10}  {segment.perm}"
        )
    return 0


def cmd_sections(args: argparse.Namespace) -> int:
    image = load_image(args.binary)
    print(f"{'сегмент':<12} {'секция':<18} {'адрес':>18} {'размер':>10}  файл")
    for section in image.sections:
        print(
            f"{section.segname:<12} {section.sectname:<18} 0x{section.addr:016x} "
            f"{_fmt_size(section.size):>10}  0x{section.offset:x}"
        )
    return 0


def cmd_symbols(args: argparse.Namespace) -> int:
    image = load_image(args.binary)
    defined = image.defined_symbols()
    if not args.imports:
        print("Определённые символы:")
        for address in sorted(defined):
            print(f"  0x{address:016x}  {defined[address]}")
    if not args.defined:
        print("\nИмпорты:")
        for name in image.import_names():
            library = ""
            for binding in image.bindings:
                if binding.name == name:
                    library = binding.library
                    break
            print(f"  {name}" + (f"  [{library}]" if library else ""))
    return 0


def cmd_disasm(args: argparse.Namespace) -> int:
    image = load_image(args.binary)
    symbols = SymbolTable(image.defined_symbols())
    if args.addr is not None:
        start = int(args.addr, 0)
    elif args.symbol:
        name = args.symbol
        start = None
        for address, symbol in image.defined_symbols().items():
            if symbol == name:
                start = address
                break
        if start is None:
            print(f"символ не найден: {name}", file=sys.stderr)
            return 2
    else:
        start = image.resolve_entry()
        if not start:
            print("не удалось определить точку входа; укажите --addr", file=sys.stderr)
            return 2
    count = max(args.count, 0)
    section = next((s for s in image.sections if s.addr <= start < s.end), None)
    if section is not None and args.addr is None and not args.overflow:
        count = min(count, max(0, (section.end - start) // 4))
    lines = [
        _disasm_line(image, symbols, start + index * 4, args.bytes, args.resolve)
        for index in range(count)
    ]
    print("\n".join(lines))
    return 0


def _disasm_line(image, symbols, pc, show_bytes, resolve) -> str:
    from .arm64 import decode

    offset = _file_offset(image, pc)
    if offset is None:
        return f"0x{pc:016x}    <в файле нет данных по этому адресу>"
    word = image.raw[offset : offset + 4]
    if len(word) < 4:
        return f"0x{pc:016x}    <конец файла>"
    insn = decode(int.from_bytes(word, "little"), pc)
    raw = word.hex() + "  " if show_bytes else ""
    line = f"0x{pc:016x}  {raw}{insn.text}"
    if resolve:
        line += f"    ; {symbols.describe(pc)}"
    return line


def _file_offset(image, address):
    for segment in image.segments:
        if segment.vmaddr <= address < segment.vmaddr + segment.filesize:
            return segment.fileoff + (address - segment.vmaddr)
    return None


def cmd_run(args: argparse.Namespace) -> int:
    image = load_image(args.binary)
    argv = [args.binary] + list(args.arg or [])
    try:
        runtime = Runtime(image, args=argv)
    except RuntimeFailure as exc:
        print(f"ошибка загрузки: {exc}", file=sys.stderr)
        return 2
    debugger = Debugger(runtime)
    for spec in args.breakpoint or []:
        try:
            debugger.add_breakpoint(spec)
        except ValueError as exc:
            print(f"точка останова: {exc}", file=sys.stderr)
            return 2
    if args.trace:
        debugger.set_trace(True)
    try:
        reason = debugger.continue_(args.steps or 500_000)
    except KeyboardInterrupt:
        print("\nпрервано пользователем")
        return 130
    if reason == "exit":
        print(f"\n[процесс завершён, код {debugger.exit_code}]", file=sys.stderr)
        return 0
    print(f"\n[{debugger.describe_stop()}]", file=sys.stderr)
    if reason == "error":
        return 1
    if args.no_repl or not sys.stdin.isatty():
        return 0 if reason != "error" else 1
    return Repl(debugger, runtime).run()


class Repl:
    def __init__(self, debugger: Debugger, runtime: Runtime):
        self.debugger = debugger
        self.runtime = runtime
        self.quiet = False
        self._need_stop = False

    def run(self) -> int:
        print("Отладчик iosdebug. Введите help для списка команд.")
        while True:
            try:
                line = input("(iosdebug) ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            try:
                if self.handle(line):
                    return 0
            except ValueError as exc:
                print(f"ошибка: {exc}")
            except RuntimeFailure as exc:
                print(f"ошибка исполнения: {exc}")
            except Exception as exc:  # noqa: BLE001 - interactive shell keeps running
                print(f"ошибка: {exc}")
            if self._need_stop:
                self.show_stop()
                self._need_stop = False

    def handle(self, line: str) -> bool:
        parts = line.split()
        command = parts[0].lower()
        args = parts[1:]
        debugger = self.debugger
        if command in ("q", "quit", "exit"):
            return True
        if command in ("h", "help", "?"):
            print(HELP_TEXT)
            return False
        if command in ("c", "cont", "continue"):
            debugger.continue_()
            self._need_stop = True
            return False
        if command in ("s", "si", "step"):
            count = int(args[0], 0) if args else 1
            for _ in range(count):
                debugger.step()
                if debugger.reason != "running":
                    break
            self._need_stop = True
            return False
        if command in ("n", "next"):
            self.step_over()
            self._need_stop = True
            return False
        if command in ("r", "regs", "registers"):
            print(debugger.registers_text())
            return False
        if command in ("bt", "backtrace", "where"):
            print("\n".join(debugger.backtrace()))
            return False
        if command in ("x", "mem"):
            if not args:
                raise ValueError("укажите адрес: x 0x100003f00 64")
            address = debugger.resolve(args[0])
            size = int(args[1], 0) if len(args) > 1 else 128
            print(debugger.hexdump(address, size))
            return False
        if command in ("dis", "disas", "disasm"):
            address = debugger.resolve(args[0]) if args else debugger.cpu.pc
            count = int(args[1], 0) if len(args) > 1 else 12
            print("\n".join(debugger.disassemble(address, count, True)))
            return False
        if command in ("bp", "break"):
            if not args:
                for address, name in debugger.breakpoints.items():
                    print(f"  {name}  0x{address:016x}")
                return False
            address = debugger.add_breakpoint(args[0])
            print(f"точка останова: 0x{address:016x} {debugger.symbols.describe(address)}")
            return False
        if command in ("bd", "delete", "del"):
            if not args:
                raise ValueError("укажите адрес или * для удаления всех точек")
            debugger.remove_breakpoint(args[0])
            return False
        if command == "watch":
            if not args:
                for address, (size, _) in debugger.watchpoints.items():
                    print(f"  0x{address:016x} ({size} байт)")
                return False
            size = int(args[1], 0) if len(args) > 1 else 8
            address = debugger.add_watchpoint(args[0], size)
            print(f"наблюдение: 0x{address:016x} ({size} байт)")
            return False
        if command == "unwatch":
            address = debugger.remove_watchpoint(args[0])
            print(f"наблюдение снято: 0x{address:016x}")
            return False
        if command == "trace":
            state = not debugger.trace_enabled
            if args:
                state = args[0].lower() in ("on", "1", "yes", "вкл")
            debugger.set_trace(state)
            print(f"трассировка: {'включена' if state else 'выключена'}")
            return False
        if command in ("info", "i"):
            print(self._info())
            return False
        if command in ("imports",):
            for name in self.runtime.imports:
                print(f"  {name}")
            return False
        print(f"неизвестная команда: {command}. Введите help.")
        return False

    def step_over(self) -> None:
        from .arm64 import CpuError, decode

        debugger = self.debugger
        cpu = debugger.cpu
        try:
            insn = decode(cpu.mem.read_u32(cpu.pc), cpu.pc)
        except CpuError:
            debugger.step()
            return
        if insn.mnemonic not in ("bl", "blr"):
            debugger.step()
            return
        return_address = (cpu.pc + 4) & 0xFFFFFFFFFFFFFFFF
        debugger.breakpoints.setdefault(return_address, "step-over")
        try:
            debugger.continue_()
        finally:
            if debugger.breakpoints.get(return_address) == "step-over":
                debugger.breakpoints.pop(return_address, None)

    def show_stop(self) -> None:
        debugger = self.debugger
        print(debugger.describe_stop())
        if debugger.reason == "exit":
            print(f"код возврата: {debugger.exit_code}")
            return
        try:
            print("  " + debugger.current_instruction(1)[0])
        except Exception:
            pass

    def _info(self) -> str:
        debugger = self.debugger
        lines = [
            f"pc=0x{debugger.cpu.pc:016x} sp=0x{debugger.cpu.sp:016x} "
            f"шагов={debugger.steps}",
            f"образ: {debugger.runtime.image.name} (база 0x{debugger.runtime.image.image_base:x})",
        ]
        if debugger.breakpoints:
            lines.append("точки останова:")
            for address, name in debugger.breakpoints.items():
                lines.append(f"  0x{address:016x} {name}")
        if debugger.watchpoints:
            lines.append("наблюдения:")
            for address, (size, _) in debugger.watchpoints.items():
                lines.append(f"  0x{address:016x} ({size} байт)")
        return "\n".join(lines)


HELP_TEXT = """Команды:
  c, continue            продолжить выполнение
  s [N], step            выполнить N инструкций (по умолчанию 1)
  n, next                выполнить до следующей инструкции, шагая через вызовы
  r, regs                показать регистры
  bt                     показать стек вызовов
  x ADDR [N]             дамп памяти (N байт, по умолчанию 128)
  dis [ADDR] [N]         дизассемблировать N инструкций
  bp [ADDR]              поставить точку останова / показать список
  bd ADDR|*              удалить точку останова
  watch ADDR [N]         наблюдение за памятью
  unwatch ADDR           снять наблюдение
  trace [on|off]         трассировка инструкций
  imports                список импортов образа
  info                   состояние отладчика
  q, quit                выход
Адреса можно задавать как 0x100003f20, x1, sp, _main, _main+0x10.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iosdebug",
        description="User-mode ARM64/Mach-O эмулятор и отладчик нативных iOS-бинарников",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    info = subparsers.add_parser("info", help="заголовок, сегменты, импорты, точка входа")
    info.add_argument("binary")
    info.set_defaults(func=cmd_info)

    sections = subparsers.add_parser("sections", help="таблица секций")
    sections.add_argument("binary")
    sections.set_defaults(func=cmd_sections)

    symbols = subparsers.add_parser("symbols", help="символы и импорты")
    symbols.add_argument("binary")
    symbols.add_argument("--imports", action="store_true", help="только импорты")
    symbols.add_argument("--defined", action="store_true", help="только определённые символы")
    symbols.set_defaults(func=cmd_symbols)

    disasm = subparsers.add_parser("disasm", help="дизассемблировать участок кода")
    disasm.add_argument("binary")
    disasm.add_argument("--symbol", help="начать с символа")
    disasm.add_argument("--addr", help="начать с адреса")
    disasm.add_argument("-n", "--count", type=int, default=20)
    disasm.add_argument("--bytes", action="store_true", help="показывать байты")
    disasm.add_argument("--resolve", action="store_true", help="показывать имена символов")
    disasm.add_argument(
        "--overflow", action="store_true", help="не останавливаться на границе секции"
    )
    disasm.set_defaults(func=cmd_disasm)

    run = subparsers.add_parser("run", help="запустить образ под отладчиком")
    run.add_argument("binary")
    run.add_argument("--arg", action="append", help="аргумент командной строки (можно несколько)")
    run.add_argument("-b", "--breakpoint", action="append", help="точка останова (адрес или символ)")
    run.add_argument("--steps", type=int, default=0, help="лимит инструкций до остановки")
    run.add_argument("--trace", action="store_true", help="включить трассировку")
    run.add_argument("--no-repl", action="store_true", help="не входить в интерактивный режим")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
