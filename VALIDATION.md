# Validation — 2026-12-19

Build: Anima LoRA Trainer 0.5.0
GUI baseline: suigin10/MOSS-LoRA-Trainer 74fe3171dfa1509bc8bb325e34f49b1b4d66dd1a
Backend target: kohya-ss/sd-scripts 88ff6b5391e89822d0463df8769591273d0d28b1

## Verified

- Python syntax compilation for the distributed modules.
- 102 automated tests (97 passed and 5 skipped in the pre-release run on Linux/Xvfb), including Anima schema/export checks, actual upstream schema/blueprint integration, cache conflict and invalidation, safetensors headers and 2.9B (40-layer) acceptance with per-model block swap bounds, archive traversal rejection, project storage/migration, resume counters, state retention, GUI project copy/save/reopen, JA/EN switching, equal separated Qwen3 button dimensions, folded Flow controls, scheduler combinations, extra argument parsing, and preservation of training hyperparameters by the runtime-speed button.
- CPU PyTorch / Accelerate optimizer-state restoration and scheduler-extension integration tests.
- Resume compatibility patch compiles against the actual pinned upstream train_network.py, with and without scheduler recalculation.
- The pinned sd-scripts v0.13.1 loader infers the DiT block count from the checkpoint (28 or 40); the trainer-side LLM Adapter overlay hook point was re-verified against the new loader source.
- Every exported training argument (56 keys of a default project) exists in the pinned upstream argument definitions.
- Every exported training argument (including samples, compile, swap and resume options) exists in the pinned upstream argument definitions.
- GUI launched on Windows and visually inspected with the blue theme. Five setting tabs and one run/log tab; Flow controls are in tab 03's Advanced settings. Model details are folded by default.
- A small Fused AdamW backward/update executed successfully on the available RTX 4070 with PyTorch 2.7.0+cu128. This checks the fused optimizer primitive, not Anima training performance.
- All 14 offered optimizers completed 2 GPU backward/update steps through the actual pinned upstream optimizer factory. All 10 offered schedulers completed 20 GPU update/schedule steps. This used tiny 8x8 tensors and the existing local dependencies, not a full isolated installer environment. Results: docs/OPTIMIZER_SMOKE.json.
- New-project values were checked against the reference Anima-Standalone-Trainer GUI templates. Old projects retain explicit saved training values while obsolete no-op keys are removed on import.

## Not verified in this build session

- Download/install of the complete isolated training environment and all optional binary wheels.
- Full model loading, an end-to-end Anima training run, actual LoRA quality, sample generation, or downstream ComfyUI compatibility.
- Windows GUI launch and visual inspection were not repeated for 0.3.3; the 0.3.1 inspection stands. The dataset audit, gradient_checkpointing_skip_blocks option and broken-project startup tolerance were verified through unit/GUI tests and config generation, not an end-to-end GPU run.
- End-to-end speed/VRAM comparisons, torch.compile performance, and the optional separate LLM Adapter weight overlay on a real model.

Model weights are not bundled. New defaults use LR 0.00005, 2000 steps, save every 100 steps; resolution is 1024px. No measured end-to-end speedup or VRAM capacity guarantee is claimed. SageAttention training is not supported.

## v0.4.0 fast character preset

- New unit tests pin the preset values (1800 steps, save every 100, skip
  blocks 4, caches on, compile off) and confirm that core defaults and
  model paths are unchanged by it. Full suite in this environment:
  101 tests ran, 98 passed and 3 skipped (the 3 skips need the optional
  sd-scripts source / GPU-only paths).
- Not verified: end-to-end GPU training at 1800 steps, the actual speed
  or VRAM effect of skipping 4 checkpointing blocks on the user's
  RTX 4070, and LoRA quality from the preset. These need a real run.

## Reproduce

From the extracted application folder:

    python -m unittest discover -s tests -v

For the upstream schema integration tests, set ANIMA_TEST_SD_SCRIPTS to the
reviewed/installed sd-scripts source directory and run with voluptuous installed.
These tests execute the original schema/dataclass/blueprint definitions, without
loading model classes or tensors. Without that source path, three tests skip.

GUI tests require Windows/tkinter and an interactive desktop. Optional CPU optimizer tests skip when torch/accelerate are unavailable. The application itself starts without installing training packages.

## v0.3.0 Anima controls

- Tested module-LR conversion, zero-LR adapter removal, manual-regex precedence,
  regularization subset/loss export, dropout/norm options, old project migration,
  frozen Text Encoder / LLM Adapter enforcement, and GUI preset/save behavior.
- Executed the actual pinned networks/lora_anima.py against a tiny synthetic
  two-block model on RTX 4070: base LR, three component LRs, and each of the three
  component-disable modes completed two GPU updates. Original base weights stayed
  unchanged. No Text Encoder or LLM Adapter LoRAs were created. Results are in
  docs/ANIMA_LAYER_SMOKE.json. This does not replace full Anima training validation.
- GUI provenance sentences were removed. New configuration controls do not
  automatically apply the article example values or overwrite saved DiT-only runs.

## v0.3.1 regression

The user log showed successful environment installation, followed by
`extra keys not allowed @ data['datasets'][0]['prior_loss_weight']`.
The previous GUI put this setting in the dataset TOML. The upstream dataclass has
a prior_loss_weight member, but the input schema permits it only through argparse.
It is now written to the trainer TOML. The real ConfigSanitizer reproduces the old
failure and accepts the corrected export. BlueprintGenerator receives loss weights
0, 0.35, 1 and 2 through the trainer namespace and preserves the regularization flags.
This verifies config parsing/propagation, not an end-to-end training run.

## v0.5.0 Anima 2.9B support

- sd-scripts pin moved from cb70b968 (v0.12.3) to 88ff6b53 (v0.13.1),
  whose anima loader counts DiT blocks from the checkpoint instead of
  fixing 28. Installations still on the previous bundled pin are
  migrated automatically on the next setup run; a user-changed commit
  is kept.
- Model check accepts 28-block and 40-block (2.9B) checkpoints and
  bounds block swap per model (0-26 / 0-38). Static validation bounds
  follow the largest supported model: block swap 0-38, gradient
  checkpointing skip blocks 0-40.
- Automated tests: 101 ran, 98 passed and 3 skipped on Linux/Xvfb;
  the upstream schema integration tests (3) were additionally run
  against the new pinned source and passed, as were the resume patch
  and adapter overlay hook checks above.
- Not verified: an end-to-end 2.9B training run on a GPU, its speed,
  VRAM use and LoRA quality. Defaults and the Fast Character preset
  remain the values proven on the 28-layer model.
