"""Alternative model for the second intermediate (Extended Data Fig. 4): Br dissociates from I2rxn, leaving an
Au-Au framework. This runs fig4_reaction_mixture_gfa.py with RETAIN_BR = False; compare the reduced chi^2
with that of the Br-retained model.
"""
import os

src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig4_reaction_mixture_gfa.py")
with open(src, encoding="utf-8") as fp:
    code = fp.read()
assert code.count("RETAIN_BR = True") == 1
code = code.replace("RETAIN_BR = True", "RETAIN_BR = False", 1)
exec(compile(code, src, "exec"), {"__file__": src, "__name__": "__main__"})
