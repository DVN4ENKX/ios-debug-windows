"""Generate a small arm64 Mach-O fixture so the CLI can be tried for real.

Usage:  py examples/make_demo.py [output-path]
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.machobuilder import MachOBuilder, BASE  # noqa: E402


def build_demo() -> bytes:
    builder = MachOBuilder("demo")
    builder.string("banner", "iosdebug demo: factorial")
    builder.string("fmt", "factorial(%d) = %d\n")
    for name in ("_puts", "_printf"):
        builder.import_symbol(name)

    def body(asm):
        asm.stp(29, 30, 31, -16, mode="pre")
        asm.add_imm(29, 31, 0)
        asm.address(0, "banner")
        asm.call("stub:_puts")
        asm.movz(0, 6)
        asm.call("factorial")
        asm.mov_reg(2, 0)
        asm.movz(1, 6)
        asm.address(0, "fmt")
        asm.call("stub:_printf")
        asm.movz(0, 0)
        asm.ldp(29, 30, 31, 16, mode="post")
        asm.ret()

        asm.label("factorial")
        asm.stp(29, 30, 31, -32, mode="pre")
        asm.add_imm(29, 31, 0)
        asm.str(19, 31, 16)
        asm.mov_reg(19, 0)
        asm.cmp_imm(0, 1)
        asm.branch_if(13, "base")
        asm.sub_imm(0, 0, 1)
        asm.call("factorial")
        asm.mul(0, 0, 19)
        asm.branch("done")
        asm.label("base")
        asm.movz(0, 1)
        asm.label("done")
        asm.ldr(19, 31, 16)
        asm.ldp(29, 30, 31, 32, mode="post")
        asm.ret()

    builder.program(body)
    return builder.build()


def main() -> int:
    target = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "examples/demo_ios")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(build_demo())
    print(f"записан {target} (база образа 0x{BASE:x}, точка входа 0x{BASE + 0x400:x})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
