"""Darwin / libSystem shims used to satisfy bound imports.

Only C-level deterministic behaviour is emulated: memory, strings, basic
stdio, process control and a few time/random helpers. Objective-C and Swift
runtime entry points are recognised and reported as unsupported rather than
silently returning junk.
"""

from __future__ import annotations

UNSUPPORTED_PREFIXES = (
    "objc_",
    "swift_",
    "_swift",
    "$s",
)


def normalize(name: str) -> str:
    return name.lstrip("_")


def _pad(text: str, width: str, flags: str) -> str:
    if not width:
        return text
    try:
        target = int(width)
    except ValueError:
        return text
    if len(text) >= target:
        return text
    pad = target - len(text)
    if "-" in flags:
        return text + " " * pad
    if "0" in flags and text and text[0] not in "+- ":
        return "0" * pad + text
    return " " * pad + text


def _trunc_signed(value: int, length: str) -> int:
    if length in ("l", "ll", "z", "t", "j"):
        value &= (1 << 64) - 1
        return value - (1 << 64) if value >> 63 else value
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >> 31 else value


def _trunc_unsigned(value: int, length: str) -> int:
    if length in ("l", "ll", "z", "t", "j"):
        return value & ((1 << 64) - 1)
    return value & 0xFFFFFFFF


def _format_number(value: int, base: int, signed: bool, flags: str, precision: str, upper: bool = False) -> str:
    if signed:
        sign = "-" if value < 0 else ("+" if "+" in flags else (" " if " " in flags else ""))
        digits = format(abs(value), "d")
    else:
        sign = "+" if "+" in flags else ""
        digits = format(value, {8: "o", 10: "d", 16: "x"}[base])
        if upper:
            digits = digits.upper()
    if precision:
        digits = digits.rjust(int(precision), "0")
    if base == 16 and "#" in flags:
        digits = ("0X" if upper else "0x") + digits
    if base == 8 and "#" in flags and not digits.startswith("0"):
        digits = "0" + digits
    return sign + digits


def format_printf(rt, fmt: str, start: int = 0) -> str:
    out: list[str] = []
    index = 0
    argi = start
    while index < len(fmt):
        ch = fmt[index]
        if ch != "%":
            out.append(ch)
            index += 1
            continue
        index += 1
        if index >= len(fmt):
            out.append("%")
            break
        if fmt[index] == "%":
            out.append("%")
            index += 1
            continue
        flags = ""
        while index < len(fmt) and fmt[index] in "-+ #0":
            flags += fmt[index]
            index += 1
        width = ""
        while index < len(fmt) and fmt[index].isdigit():
            width += fmt[index]
            index += 1
        precision = ""
        if index < len(fmt) and fmt[index] == ".":
            index += 1
            while index < len(fmt) and fmt[index].isdigit():
                precision += fmt[index]
                index += 1
        length = ""
        while index < len(fmt) and fmt[index] in "hljzt":
            length += fmt[index]
            index += 1
        if index >= len(fmt):
            break
        spec = fmt[index]
        index += 1
        if spec == "s":
            ptr = rt.arg(argi)
            argi += 1
            text = "(null)" if ptr == 0 else rt.cstr(ptr)
            if precision:
                text = text[: int(precision)]
            out.append(_pad(text, width, flags))
        elif spec == "c":
            value = rt.arg(argi)
            argi += 1
            out.append(_pad(chr(value & 0xFF), width, flags))
        elif spec in "di":
            value = _trunc_signed(rt.arg(argi), length)
            argi += 1
            out.append(_pad(_format_number(value, 10, True, flags, precision), width, flags))
        elif spec in "uoxX":
            value = _trunc_unsigned(rt.arg(argi), length)
            argi += 1
            base = 10 if spec == "u" else 8 if spec == "o" else 16
            out.append(
                _pad(_format_number(value, base, False, flags, precision, spec == "X"), width, flags)
            )
        elif spec == "p":
            value = rt.arg(argi)
            argi += 1
            out.append(_pad(hex(value), width, flags))
        else:
            out.append("%" + spec)
    return "".join(out)


def _puts(rt) -> int:
    addr = rt.arg(0)
    text = rt.cstr(addr) if addr else "(null)"
    rt.write_stdout(text + "\n")
    return len(text) + 1


def _printf(rt) -> int:
    fmt_addr = rt.arg(0)
    text = format_printf(rt, rt.cstr(fmt_addr), 1)
    rt.write_stdout(text)
    return len(text)


def _snprintf(rt) -> int:
    dst = rt.arg(0)
    size = rt.arg(1)
    fmt_addr = rt.arg(2)
    text = format_printf(rt, rt.cstr(fmt_addr), 3)
    if size:
        payload = text.encode("utf-8")[: max(size - 1, 0)]
        rt.mem.write(dst, payload + b"\x00")
    return len(text)


def _sprintf(rt) -> int:
    dst = rt.arg(0)
    fmt_addr = rt.arg(1)
    text = format_printf(rt, rt.cstr(fmt_addr), 2)
    rt.mem.write(dst, text.encode("utf-8") + b"\x00")
    return len(text)


def _putchar(rt) -> int:
    value = rt.arg(0) & 0xFF
    rt.write_stdout(chr(value))
    return value


def _write(rt) -> int:
    fd = rt.arg(0)
    buf = rt.arg(1)
    count = rt.arg(2)
    try:
        data = rt.mem.read(buf, count)
    except Exception as exc:
        rt.write_stderr(f"write(): {exc}\n")
        return -1
    if fd == 2:
        rt.write_stderr(data.decode("utf-8", "replace"))
    else:
        rt.write_stdout(data.decode("utf-8", "replace"))
    return count


def _read(rt) -> int:
    return 0


def _exit(rt) -> None:
    rt.exit(int(rt.arg(0)) & 0xFF)


def _abort(rt) -> None:
    rt.write_stderr("abort() called\n")
    rt.exit(134)


def _strlen(rt) -> int:
    return len(rt.cstr(rt.arg(0)))


def _strnlen(rt) -> int:
    return min(len(rt.cstr(rt.arg(0))), rt.arg(1))


def _strcmp(rt) -> int:
    a = rt.cstr(rt.arg(0))
    b = rt.cstr(rt.arg(1))
    return (a > b) - (a < b)


def _strncmp(rt) -> int:
    n = rt.arg(2)
    a = rt.mem.read(rt.arg(0), n)
    b = rt.mem.read(rt.arg(1), n)
    return (a > b) - (a < b)


def _strcpy(rt) -> int:
    dst = rt.arg(0)
    data = rt.cstr(rt.arg(1)).encode("utf-8") + b"\x00"
    rt.mem.write(dst, data)
    return dst


def _strncpy(rt) -> int:
    dst = rt.arg(0)
    n = rt.arg(2)
    data = rt.cstr(rt.arg(1)).encode("utf-8")
    payload = data[:n].ljust(n, b"\x00")
    rt.mem.write(dst, payload)
    return dst


def _strcat(rt) -> int:
    dst = rt.arg(0)
    head = rt.cstr(dst)
    tail = rt.cstr(rt.arg(1))
    rt.mem.write(dst, (head + tail).encode("utf-8") + b"\x00")
    return dst


def _strchr(rt) -> int:
    addr = rt.arg(0)
    needle = rt.arg(1) & 0xFF
    text = rt.cstr(addr).encode("utf-8")
    index = text.find(bytes([needle]))
    if index < 0:
        return 0
    return addr + index


def _memcpy(rt) -> int:
    dst = rt.arg(0)
    src = rt.arg(1)
    n = rt.arg(2)
    if n:
        rt.mem.write(dst, rt.mem.read(src, n))
    return dst


def _memmove(rt) -> int:
    return _memcpy(rt)


def _memset(rt) -> int:
    dst = rt.arg(0)
    value = rt.arg(1) & 0xFF
    n = rt.arg(2)
    if n:
        rt.mem.write(dst, bytes([value]) * n)
    return dst


def _bzero(rt) -> None:
    dst = rt.arg(0)
    n = rt.arg(1)
    if n:
        rt.mem.write(dst, bytes(n))
    return 0


def _memcmp(rt) -> int:
    n = rt.arg(2)
    a = rt.mem.read(rt.arg(0), n)
    b = rt.mem.read(rt.arg(1), n)
    return (a > b) - (a < b)


def _malloc(rt) -> int:
    return rt.allocate(rt.arg(0))


def _calloc(rt) -> int:
    count = rt.arg(0)
    size = rt.arg(1)
    return rt.allocate(count * size, zero=True)


def _realloc(rt) -> int:
    old = rt.arg(0)
    size = rt.arg(1)
    new = rt.allocate(size)
    if old:
        try:
            rt.mem.write(new, rt.mem.read(old, size))
        except Exception:
            pass
    return new


def _free(rt) -> None:
    return 0


def _atoi(rt) -> int:
    text = rt.cstr(rt.arg(0)).strip()
    digits = ""
    for index, ch in enumerate(text):
        if ch in "+-" and index == 0:
            digits += ch
        elif ch.isdigit():
            digits += ch
        else:
            break
    try:
        return int(digits) & 0xFFFFFFFF
    except ValueError:
        return 0


def _strtol(rt) -> int:
    text = rt.cstr(rt.arg(0)).strip()
    base = rt.arg(2) or 10
    digits = ""
    for index, ch in enumerate(text):
        if ch in "+-" and index == 0:
            digits += ch
            continue
        if ch.isdigit() or (base == 16 and ch.lower() in "abcdef"):
            digits += ch
        else:
            break
    try:
        return int(digits, base) & ((1 << 64) - 1)
    except ValueError:
        return 0


def _abs(rt) -> int:
    return abs(_trunc_signed(rt.arg(0), ""))


def _mach_absolute_time(rt) -> int:
    return rt.ticks


def _mach_timebase_info(rt) -> int:
    info = rt.arg(0)
    if info:
        rt.mem.write_u32(info, 1)
        rt.mem.write_u32(info + 4, 1)
    return 0


def _arc4random(rt) -> int:
    return rt.next_random() & 0xFFFFFFFF


def _arc4random_uniform(rt) -> int:
    upper = rt.arg(0)
    if upper == 0:
        return 0
    return rt.next_random() % upper


def _getpid(rt) -> int:
    return 4242


def _getuid(rt) -> int:
    return 501


def _time(rt) -> int:
    return 1_700_000_000


def _clock(rt) -> int:
    return rt.ticks


def _getenv(rt) -> int:
    return 0


def _os_log(rt) -> None:
    fmt_addr = rt.arg(1)
    text = format_printf(rt, rt.cstr(fmt_addr), 2)
    rt.write_stderr(f"[os_log] {text}\n")
    return 0


def _os_log_error(rt) -> None:
    return _os_log(rt)


def _nslog(rt) -> None:
    fmt_addr = rt.arg(0)
    text = format_printf(rt, rt.cstr(fmt_addr), 1)
    rt.write_stderr(f"[NSLog] {text}\n")
    return 0


def _stack_chk_fail(rt) -> None:
    rt.fail("__stack_chk_fail: stack canary corrupted")


def _assert_rtn(rt) -> None:
    function = rt.cstr(rt.arg(0))
    file = rt.cstr(rt.arg(1))
    line = rt.arg(2)
    expression = rt.cstr(rt.arg(3))
    rt.fail(f"Assertion failed: {expression} ({function} at {file}:{line})")


def _cxa_atexit(rt) -> int:
    return 0


def _pthread_mutex_init(rt) -> int:
    return 0


def _pthread_mutex_lock(rt) -> int:
    return 0


def _pthread_mutex_unlock(rt) -> int:
    return 0


def _unsupported(rt) -> None:
    rt.fail(rt.current_import + ": Objective-C / Swift runtime is not emulated")


def default_shims() -> dict[str, object]:
    table = {
        "puts": _puts,
        "printf": _printf,
        "snprintf": _snprintf,
        "sprintf": _sprintf,
        "putchar": _putchar,
        "write": _write,
        "read": _read,
        "exit": _exit,
        "_exit": _exit,
        "abort": _abort,
        "strlen": _strlen,
        "strnlen": _strnlen,
        "strcmp": _strcmp,
        "strncmp": _strncmp,
        "strcpy": _strcpy,
        "strncpy": _strncpy,
        "strcat": _strcat,
        "strchr": _strchr,
        "memcpy": _memcpy,
        "memmove": _memmove,
        "memset": _memset,
        "bzero": _bzero,
        "memcmp": _memcmp,
        "malloc": _malloc,
        "calloc": _calloc,
        "realloc": _realloc,
        "free": _free,
        "atoi": _atoi,
        "strtol": _strtol,
        "strtoul": _strtol,
        "abs": _abs,
        "labs": _abs,
        "mach_absolute_time": _mach_absolute_time,
        "mach_timebase_info": _mach_timebase_info,
        "arc4random": _arc4random,
        "arc4random_uniform": _arc4random_uniform,
        "getpid": _getpid,
        "getuid": _getuid,
        "time": _time,
        "clock": _clock,
        "getenv": _getenv,
        "os_log": _os_log,
        "os_log_error": _os_log_error,
        "os_log_fault": _os_log_error,
        "os_log_default": _os_log,
        "NSLog": _nslog,
        "stack_chk_fail": _stack_chk_fail,
        "assert_rtn": _assert_rtn,
        "cxa_atexit": _cxa_atexit,
        "pthread_mutex_init": _pthread_mutex_init,
        "pthread_mutex_lock": _pthread_mutex_lock,
        "pthread_mutex_unlock": _pthread_mutex_unlock,
    }
    for name in ("objc_msgSend", "objc_retain", "objc_release", "objc_alloc", "objc_autoreleasePoolPush", "objc_autoreleasePoolPop", "objc_storeStrong"):
        table[name] = _unsupported
    return table
