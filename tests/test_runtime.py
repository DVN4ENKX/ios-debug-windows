import io
import unittest

from iosdebug.cli import Repl
from iosdebug.debugger import Debugger
from iosdebug.macho import MachOImage
from iosdebug.runtime import ProgramExit, Runtime, RuntimeFailure

from tests.machobuilder import BASE, MachOBuilder


def run(builder: MachOBuilder, args=None, limit: int = 100_000):
    image = MachOImage.from_bytes(builder.build(), "fixture")
    stdout = io.StringIO()
    stderr = io.StringIO()
    runtime = Runtime(image, args=args or ["fixture"], stdout=stdout, stderr=stderr)
    reason = runtime.run(limit)
    return runtime, stdout.getvalue(), stderr.getvalue(), reason


def prologue(asm):
    asm.stp(29, 30, 31, -16, mode="pre")
    asm.mov_reg(29, 31)


def epilogue(asm):
    asm.ldp(29, 30, 31, 16, mode="post")
    asm.ret()


class HelloProgramTests(unittest.TestCase):
    def test_puts(self):
        builder = MachOBuilder("hello")
        builder.string("msg", "hello")
        builder.import_symbol("_puts")

        def body(asm):
            prologue(asm)
            asm.address(0, "msg")
            asm.call("stub:_puts")
            asm.movz(0, 0)
            epilogue(asm)

        builder.program(body)
        runtime, out, _err, reason = run(builder)
        self.assertEqual(out, "hello\n")
        self.assertEqual(reason, "exit")
        self.assertEqual(runtime.exit_code, 0)

    def test_printf_sum(self):
        builder = MachOBuilder("sum")
        builder.string("fmt", "sum=%d\n")
        builder.import_symbol("_printf")

        def body(asm):
            prologue(asm)
            asm.movz(0, 0)
            asm.movz(1, 1)
            asm.label("loop")
            asm.add_reg(0, 0, 1)
            asm.add_imm(1, 1, 1)
            asm.cmp_imm(1, 10)
            asm.branch_if(13, "loop")
            asm.mov_reg(1, 0)
            asm.address(0, "fmt")
            asm.call("stub:_printf")
            epilogue(asm)

        builder.program(body)
        _runtime, out, _err, reason = run(builder)
        self.assertEqual(out, "sum=55\n")
        self.assertEqual(reason, "exit")

    def test_recursive_factorial(self):
        builder = MachOBuilder("factorial")
        builder.string("fmt", "%d\n")
        builder.import_symbol("_printf")

        def body(asm):
            prologue(asm)
            asm.movz(0, 5)
            asm.call("factorial")
            asm.mov_reg(1, 0)
            asm.address(0, "fmt")
            asm.call("stub:_printf")
            epilogue(asm)

            asm.label("factorial")
            asm.stp(29, 30, 31, -32, mode="pre")
            asm.mov_reg(29, 31)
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
        _runtime, out, _err, reason = run(builder)
        self.assertEqual(out, "120\n")
        self.assertEqual(reason, "exit")

    def test_malloc_and_strings(self):
        builder = MachOBuilder("strings")
        builder.string("fmt", "%s=%d\n")
        builder.string("text", "abc")
        for name in ("_malloc", "_strcpy", "_strlen", "_printf"):
            builder.import_symbol(name)

        def body(asm):
            asm.stp(29, 30, 31, -32, mode="pre")
            asm.mov_reg(29, 31)
            asm.movz(0, 32)
            asm.call("stub:_malloc")
            asm.mov_reg(19, 0)
            asm.mov_reg(0, 19)
            asm.address(1, "text")
            asm.call("stub:_strcpy")
            asm.mov_reg(0, 19)
            asm.call("stub:_strlen")
            asm.mov_reg(2, 0)
            asm.mov_reg(1, 19)
            asm.address(0, "fmt")
            asm.call("stub:_printf")
            asm.ldp(29, 30, 31, 32, mode="post")
            asm.ret()

        builder.program(body)
        _runtime, out, _err, reason = run(builder)
        self.assertEqual(out, "abc=3\n")

    def test_exit_code(self):
        builder = MachOBuilder("exit")
        builder.program(lambda asm: (asm.movz(0, 7), asm.ret()))
        runtime, _out, _err, reason = run(builder)
        self.assertEqual(reason, "exit")
        self.assertEqual(runtime.exit_code, 7)

    def test_relocated_image_runs(self):
        builder = MachOBuilder("relocated")
        builder.string("msg", "relocated")
        builder.import_symbol("_puts")

        def body(asm):
            prologue(asm)
            asm.address(0, "msg")
            asm.call("stub:_puts")
            asm.movz(0, 0)
            epilogue(asm)

        builder.program(body)
        image = MachOImage.from_bytes(builder.build(), "relocated")
        image.relocate(0x200000000)
        stdout = io.StringIO()
        runtime = Runtime(image, stdout=stdout, stderr=io.StringIO())
        self.assertEqual(runtime.run(10_000), "exit")
        self.assertEqual(stdout.getvalue(), "relocated\n")

    def test_unsupported_import_reports(self):
        builder = MachOBuilder("objc")
        builder.import_symbol("_objc_msgSend")

        def body(asm):
            asm.movz(0, 0)
            asm.call("stub:_objc_msgSend")
            asm.ret()

        builder.program(body)
        with self.assertRaises(RuntimeFailure) as ctx:
            run(builder)
        self.assertIn("objc_msgSend", str(ctx.exception))


class DebuggerTests(unittest.TestCase):
    def make_runtime(self):
        builder = MachOBuilder("debug")
        builder.string("fmt", "%d\n")
        builder.import_symbol("_printf")

        def body(asm):
            prologue(asm)
            asm.movz(0, 4)
            asm.call("square")
            asm.mov_reg(1, 0)
            asm.address(0, "fmt")
            asm.call("stub:_printf")
            asm.movz(0, 0)
            epilogue(asm)

            asm.label("square")
            asm.stp(29, 30, 31, -16, mode="pre")
            asm.mov_reg(29, 31)
            asm.mul(0, 0, 0)
            asm.ldp(29, 30, 31, 16, mode="post")
            asm.ret()

        builder.program(body)
        image = MachOImage.from_bytes(builder.build(), "debug")
        stdout = io.StringIO()
        runtime = Runtime(image, stdout=stdout, stderr=io.StringIO())
        return Debugger(runtime), stdout

    def test_breakpoint_and_backtrace(self):
        debugger, _stdout = self.make_runtime()
        address = debugger.add_breakpoint("square")
        self.assertEqual(debugger.cpu.pc, BASE + 0x400)
        reason = debugger.continue_()
        self.assertEqual(reason, "breakpoint")
        self.assertEqual(debugger.cpu.pc, address)
        frames = debugger.backtrace()
        self.assertTrue(any("square" in frame for frame in frames), frames)
        self.assertTrue(any("main" in frame for frame in frames), frames)

    def test_step_and_registers(self):
        debugger, _stdout = self.make_runtime()
        debugger.step()
        self.assertEqual(debugger.cpu.pc, BASE + 0x404)
        text = debugger.registers_text()
        self.assertIn("pc", text)
        self.assertIn("sp", text)

    def test_run_to_completion(self):
        debugger, stdout = self.make_runtime()
        reason = debugger.continue_()
        self.assertEqual(reason, "exit")
        self.assertEqual(debugger.exit_code, 0)
        self.assertEqual(stdout.getvalue(), "16\n")

    def test_step_over_call(self):
        debugger, _stdout = self.make_runtime()
        for _ in range(4):
            debugger.step()
        call_pc = debugger.cpu.pc
        Repl(debugger, debugger.rt).step_over()
        self.assertEqual(debugger.cpu.pc, (call_pc + 4) & 0xFFFFFFFFFFFFFFFF)

    def test_disassemble_at_entry(self):
        debugger, _stdout = self.make_runtime()
        lines = debugger.disassemble(debugger.cpu.pc, 3, True)
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("0x0000000100000400"))


if __name__ == "__main__":
    unittest.main()
