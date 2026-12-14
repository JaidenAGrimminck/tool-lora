# Farhan's 7,000-update D2L submission record

The [results table](../PROJECT_STATUS.md#farhans-optimized-d2l-continuation) reports
**751/1,600 (46.9375%)**, versus **677/1,600 (42.3125%)** for Farhan's 5,000-update
query-only checkpoint. The 5,000-update count was verified from archived predictions.
The 7,000-update count is reported. The selected checkpoint is the only
7,000-update artifact provided. The official report, run manifest, raw predictions
and evaluation job ID are unavailable. The launcher’s expected CFS results
directory was absent when checked from the submission account.

## Code and configuration

| Stage | Branch and pinned commit | Required files (relative to that commit) |
|---|---|---|
| 5,000-update starting model | [`farhan/validation-continuation` · `24589479ead64fa02ad85ec7be35b286192f5944`][prior-train] | `tool_selection/validation_continuation.py`, `tool_selection/scripts/perlmutter_validation_continuation.slurm`; the earlier resolved config and Arrow cache references are inherited through its saved plan. |
| Extended training, job `62710694` | [`farhan/extended-continuation` · `8372210057b70f311a2b730526d06a04de5bd8a5`][train] | `tool_selection/EXTENDED_CONTINUATION.md`, `tool_selection/extended_continuation.py`, `tool_selection/validation_continuation.py`, `tool_selection/resume_epoch_boundary.py`, `tool_selection/scripts/perlmutter_extended_continuation.slurm`. |
| CPU recovery of job `62710694` | [`farhan/extended-recovery` · `95fcf68c36fdd2aa2554328ce2b8abde4a34876c`][recovery-branch]; extended recovery implementation introduced at [`3b6d9f0a446e2ff9a9e7a0cf513963c0b9f4434c`][recover] | `tool_selection/scripts/recover_extended_outputs.py`. The branch tip adds a separate direct-filtered recovery script, which is unrelated to this result. |
| 7,000-update official evaluator implementation | [`farhan/best-official-evaluation` · `2e0a84dc4fd1da5b0554be8fa5388f34d6c3d264`][eval] | `tool_selection/BEST_OFFICIAL_EVALUATION.md`, `tool_selection/best_official_evaluation.py`, `tool_selection/scripts/perlmutter_best_official_evaluation.slurm`, `tool_selection/scripts/start_best_official_evaluation.sh`, and the worker `tool_selection/eval_adapter.py` with `adapter_prompts.py` and `jamal_data.py`. |
| 5,000-update official comparison, job `62677076` | [`farhan/final-evaluation` · `0d8dfe78ead94810497b69b2780469f69b0b1510`][prior-eval] | `tool_selection/final_evaluation.py`, `tool_selection/scripts/perlmutter_final_evaluation.slurm`, and the same core official evaluator. |

The pinned extended training protocol resumes the full Trainer state from Farhan's
5,000-update `checkpoint-1500` (job `62627653`). It specifies the exact 60,284
filtered examples and 24,081 packed rows in their saved Arrow caches, seed 5470,
one GPU, batch 1 with eight accumulation steps, learning rate `1e-5`, a frozen base
model, and Transformers 4.51.3 / Accelerate 1.6.0. The recovery layout puts the
resolved settings under `results/continuation_config.yaml` and `results/plan.json`,
including `original_config`,
`versions`, `source_files`, `caches` and `snapshots`. The cache files and the 512/842-row
validation snapshots are external dependencies. The training launcher expects the
prior plan and snapshots under `$PSCRATCH/tool-lora-validation-continuation/tmp/validation_continuation/`.
The archived training plan is the record of exact input paths and hashes; access to
its scratch inputs must be verified for a training replay.

The counter is local to the filtered stage: **3,500 inherited + 3,500 filtered =
7,000 total** additional updates after released D2L. The selected checkpoint is
2,000 updates beyond the 5,000-update start. The training job saved a later
8,000-update checkpoint; the 7,000-update checkpoint was chosen using the saved
512-row development scores (240/512, 46.875%, per the branch record). The later
842-row validation panel was for reporting only. The recovery script preserved the
checkpoint after the job failed during that reporting stage.

The pinned evaluator specifies `google/gemma-2-2b-it`, the full catalog internalized by
D2L, `adapter_query_only_v1`, candidate-constrained greedy decoding, eager attention
(`--no-flash-attn`), seed 5470, all eight files with no row limit, and the
[frozen SHA-256 list](../tool_selection/data/jamal_eval_SHA256SUMS). The worker is
designed to check a node-local copy against the recovery digest. Without the run
manifest, the executed settings and environment are not verified. The launch code
does not pin a Gemma Hub revision. A version-identical replay also needs the original
Gemma snapshot in the Hugging Face cache.

## Evidence to include or reference

- **Selected weights and expected recovery layout:** under
  `/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation/job-62710694/recovery-20261206T054533168387Z/`.
  The selected weights are `checkpoints/selected/checkpoint-3500/pytorch_model.bin`.
  SHA-256 computed on Perlmutter:
  `c2d2457bcea737446be3600d14f8d46f545512c2d939dfacaaf10847194c9c10`.
  The recovery code saves the reference SHA-256 in `recovery_manifest.json`, and
  preserves the resume state plus `results/plan.json`, `continuation_config.yaml`,
  `training_status.json`, `report.json` and development scores under `results/selection/`
  when those files are present. The recovery metadata was not supplied. Keep the
  weights and any resume state on CFS.
- **5,000-update resume state:** `/global/cfs/cdirs/m4999/farhan-data/farhan-validation-continuation/job-62627653/backup-20261205T064900Z/checkpoints/filtered/checkpoint-1500/`.
  Starting weights SHA-256: `6bda33e64bb27eed4a40b2db5582403d261ec9d4fed77d6a7a73a9a5de31a49e`.
- **Missing 7,000-update official evidence:** The launcher would archive to
  `/global/cfs/cdirs/m4999/farhan-data/farhan-best-official-evaluation/job-<official-job-id>/`.
  The submission does not include an official evaluation job ID or outputs. A
  score audit would need
  `evaluations/filtered7000/<run>/{manifest.json,summary.json,predictions_*.jsonl}`.
  The launcher also saves `plan.json`, `status.json`, `report.json` and
  `backup_manifest.json` to document the run and backup.
- **5,000-update official evidence:**
  `/global/cfs/cdirs/m4999/farhan-data/farhan-final-evaluation/job-62677076/evaluations/filtered5000/20261205T105822Z_filtered5000/`.
  A verified local copy is in `reduced-20261205T211625Z.tar.gz` (SHA-256
  `cbf8ef737b8f2e29eee08076f766b19339d4b88a347c7fa68a4c8218d0ab41f8`).
- **Jimmy's original Setup 4 sweep:** `setup4_full_predictions.tar.gz` (SHA-256
  `bf0209174df687b3763d2d7987736b7540d0335b86e9d0b0d847bb341b84bb0e`) contains the
  eleven official evaluations. `setup4-training-provenance-20261206T014618Z.tar.gz`
  (SHA-256 `109ec69e4161e811d141e816803790356865aa35d42a4d53bf70d1d4f1084c21`) covers
  training job `62315143`. These archives and the existing `poster_analysis/`
  pipeline are separate from Farhan's trajectory and are not tracked on `main`.
  The local `tool-lora-poster-final-20261206.zip` (SHA-256
  `207e403fc1f23b4b2dcae085a1e82ece082e40ec6f1a09066f0b75d74ee2ca46`) contains the
  pipeline and these older archives; it does not include any 7,000-update predictions.

The GitHub repository is private. Submit the code bundle or confirm that reviewers
can access the pinned commits. The offline bundle includes `main` and the pinned
Farhan branch refs. Clone it with
`git clone -b main /path/to/tool-lora-submission-code.bundle tool-lora-submission`.
The CFS evidence and course data require their own access.

## Perlmutter: verify the available checkpoint

On a Perlmutter login node, compare the weights with the recorded SHA-256:

```bash
checkpoint=/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation/job-62710694/recovery-20261206T054533168387Z/checkpoints/selected/checkpoint-3500/pytorch_model.bin
printf '%s  %s\n' 'c2d2457bcea737446be3600d14f8d46f545512c2d939dfacaaf10847194c9c10' "$checkpoint" |
  sha256sum --check -
```

The recorded digest identifies the file read on Perlmutter. It has not been
compared with the recovery manifest and does not verify the reported score.

Use this wording for the poster: **“Farhan’s development-selected 7,000-update
checkpoint was reported at 46.94% (751/1,600), versus 42.31% (677/1,600) for the
archived 5,000-update checkpoint.”** The code and checkpoint path support evaluator
replay with the required model and dataset access. The submission cannot reproduce
the reported score from stored predictions. The Slurm launchers are historical
references.

If all eight official prediction files become available, pair the two runs on
the ordered frozen records using the archived `poster_analysis/scripts/common.py`
validator and `analyze_sweep.py` query-cluster bootstrap. There is no paired
interval in this submission.

[prior-train]: https://github.com/JaidenAGrimminck/tool-lora/tree/24589479ead64fa02ad85ec7be35b286192f5944
[train]: https://github.com/JaidenAGrimminck/tool-lora/tree/8372210057b70f311a2b730526d06a04de5bd8a5
[recovery-branch]: https://github.com/JaidenAGrimminck/tool-lora/tree/95fcf68c36fdd2aa2554328ce2b8abde4a34876c
[recover]: https://github.com/JaidenAGrimminck/tool-lora/blob/3b6d9f0a446e2ff9a9e7a0cf513963c0b9f4434c/tool_selection/scripts/recover_extended_outputs.py
[eval]: https://github.com/JaidenAGrimminck/tool-lora/tree/2e0a84dc4fd1da5b0554be8fa5388f34d6c3d264
[prior-eval]: https://github.com/JaidenAGrimminck/tool-lora/tree/0d8dfe78ead94810497b69b2780469f69b0b1510
