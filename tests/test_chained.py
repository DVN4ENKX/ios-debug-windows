import io
import unittest

from iosdebug.macho import MachOImage
from iosdebug.runtime import Runtime

from tests.machobuilder import MachOBuilder


def build(chained: bool) -> MachOBuilder:
    builder = MachOBuilder("chained" if chained else "dyldinfo")
    if chained:
        builder.use_chained_fixups()
    builder.string("fmt", "%d\n")
    builder.import_symbol("_printf")

    def body(asm):
        asm.stp(29, 30, 31, -16, mode="pre")
        asm.add_imm(29, 31, 0)
        asm.movz(0, 6)
        asm.call("square")
        asm.mov_reg(1, 0)
        asm.address(0, "fmt")
        asm.call("stub:_printf")
        asm.movz(0, 0)
        asm.ldp(29, 30, 31, 16, mode="post")
        asm.ret()

        asm.label("square")
        asm.mul(0, 0, 0)
        asm.ret()

    builder.program(body)
    return builder


class ChainedFixupTests(unittest.TestCase):
    def test_parser_sees_chained_format(self):
        image = MachOImage.from_bytes(build(True).build(), "chained")
        self.assertIsNotNone(image.chained)
        self.assertEqual(image.chained.imports_format, 1)
        self.assertEqual(image.chained.pointer_format, 2)
        self.assertEqual([binding.name for binding in image.bindings], ["_printf"])

    def test_chained_program_runs_like_dyld_info(self):
        image = MachOImage.from_bytes(build(True).build(), "chained")
        stdout = io.StringIO()
        runtime = Runtime(image, stdout=stdout, stderr=io.StringIO())
        reason = runtime.run(10_000)
        self.assertEqual(reason, "exit")
        self.assertEqual(stdout.getvalue(), "36\n")
        self.assertEqual(runtime.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
