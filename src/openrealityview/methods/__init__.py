"""The three P6 driving methods, one folder each (shared infrastructure stays in ``openrealityview.worldmodel``).

* ``jepa_sigreg``  main method: JEPA world model + SIGReg + CEM planning over cost heads (profile gpu_main)
* ``law_style``    baseline: BC + auxiliary latent world-model loss, no planning (--mode law)
* ``tdmpc_style``  baseline: stop-grad latent consistency + TD value head + terminal value (profile abl_tdmpc)

Imports nothing at package level, so the shared modules can import a method's pieces without import cycles.
"""
