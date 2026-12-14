# FLIP-MCL on our own datasets

This package follows the FLIP-MCL paper (ICCV 2023) as a blueprint: the same model, losses and hyperparameters. It trains and tests on the datasets we have locally instead of the paper's MCIO/WCS benchmarks. The official scripts in `code/FLIP/*.py` are untouched.

All commands run from `code/FLIP/` with the venv `../.venv/bin/python` (written as `PY` below).

## 1. Preprocess (once)
```bash
PY -m custom.prep.build_manifests          # C, M, O, L, S  -> datasets/processed/manifests/*.csv
PY -m custom.prep.extract_celeba           # CA (streams the split zip, crops with the provided boxes)
PY -m custom.prep.crop_faces               # I, N, W (YuNet face detection + crop)
```
| code | dataset | role |
|---|---|---|
| C, M, O, L, S | CASIA-FASD, MSU-MFSD, OULU-NPU, LCC-FASD, SiW | LODO domains |
| CA | CelebA-Spoof (subject-balanced subset) | always a training source; its test split is used only in Production |
| I, N, W | Replay subset (280 images), NUAA, wild videos | unseen test sets only |

Notes:
- CASIA's `fs*`/`bs*` files are pre-augmented copies and are dropped.
- The Kaggle SiW split shares subjects between train/val/test, so SiW is pooled and re-split by subject (65/15/20).
- C and M have no dev split, so ~15% of their train subjects are moved to dev.

## 2. Track
```bash
bash custom/scripts/mlflow_server.sh       # UI at http://127.0.0.1:5000
```
- Experiments: `FLIP-MCL/LODO` and `FLIP-MCL/Production`. Each config is a parent run with one nested child run per seed.
- Per child run:
  - losses every 10 iterations
  - dev metrics every 100 iterations
  - test metrics every 500 iterations
  - GPU/CPU system metrics
  - final per-test-set ROC/histogram plots and per-video score CSVs
- After `report.py` runs, each parent run also shows mean/std over its seeds (`agg_*` metrics).

## Chosen recipe: fp16 (`*_fp16.yaml` configs)
On 2026-11-19 the fp16 recipe was chosen over fp32. fp16 emulates the original code: CLIP matrices are kept at fp16 precision, which leaves the backbone nearly frozen.

- **Evidence:** on seed 0 with CASIA and MSU held out, fp16 had lower HTER at the source-dev threshold on all 6 test sets (about 10% vs 16% on average). That is the setting that matters, because the user's own data is reserved for final evaluation only.
- **Trade-off:** fp32 ranked MSU better (AUC 96 vs 89).
- **Leftover fp32 runs:** the completed lodo_C and lodo_M fp32 runs remain only as a reference.
- **Current queue:** `lodo_{C,M,O,L,S}_fp16` + `production_fp16` x 3 seeds.

## 3. Train (pausable, resumable)
Training runs as **queues**: a text file in `custom/queues/` listing configs and seeds. Every run can be paused at any time and continues where it stopped, including after a reboot.
```bash
bash custom/scripts/resume.sh custom/queues/e1_dino_ft_screen.txt   # start a queue in the background (2 GPUs)
bash custom/scripts/status.sh                                       # done / running @ iter / paused / pending, ETA
bash custom/scripts/pause.sh                                        # every job saves a checkpoint and stops
bash custom/scripts/resume.sh                                       # continue the active queue (e.g. after a reboot)
```
- **Shutting down the machine:** this is a pause too. The OS sends SIGTERM, which saves a checkpoint, and run `resume.sh` afterwards.
- **Hard power-off:** loses at most ~10 minutes, because a full checkpoint (`ckpt.pth`) is also written every 10 minutes. It is written atomically, so a crash mid-save keeps the previous one.
- **MLflow:** a resumed run continues the **same MLflow run**, and `metrics.jsonl` is trimmed back to the checkpoint step, so neither has duplicates.
- **Data stream:** this is deterministic per (seed, iteration) (`loader: stream`), so after a resume the model sees exactly the batches it would have seen. GPU kernels are not bit-deterministic, though, so two runs (paused or not) differ by normal seed-level noise.
- **Finished seeds** (`results.json`) are skipped. `ckpt.pth` is deleted once a run finishes; `best.pth` and `last.pth` stay.

Single runs and utilities:
```bash
CUDA_VISIBLE_DEVICES=0 PY -m custom.train --config custom/configs/dino_ft_lodo_M.yaml --seed 0   # Ctrl-C pauses; rerun resumes
PY -m custom.train --config ... --no_resume            # start over (moves the old ckpt aside)
PY -m custom.train --config ... --iters 50 --eval_every 25 --smoke   # smoke test (logs to <family>/Smoke)
PY custom/scripts/make_configs.py                      # regenerate the experiment-ladder configs + queues
PY -m custom.compare                                   # screen table: every rung vs the FLIP baseline
PY -m custom.report                                    # results/summary_best.{csv,md} (+ MLflow agg_* metrics)
PY -m custom.zeroshot                                  # untrained CLIP lower bound
PY -m custom.calibration --protocol LODO               # few-shot threshold-calibration study
```

## 4. Experiments (from 2026-11-20)
The same data, splits, protocols and metrics as the FLIP baseline. Each experiment changes one thing.
- **Model:** `model: dino` selects `custom/models_dino.py`, which is DINOv2 ViT-B/14 with 4 registers (timm `vit_base_patch14_reg4_dinov2.lvd142m`, Apache-2.0).
- **Logging:** runs go to the MLflow experiments `DINO/LODO` and `DINO/Production`.

| rung | config prefix | change vs previous rung |
|---|---|---|
| E0 | `lodo_*_fp16` | FLIP-MCL fp16 baseline (done; screen score 17.57 on seed 0, 18.23 over 3 seeds) |
| E1 | `dino_ft_*` | (screen 7.76, kept) DINOv2-B/14-reg4, full fine-tune, linear head on CLS, CE. AdamW lr 5e-6 backbone / 5e-5 head, wd 0.05, cosine with 200-step warmup, clip 1.0. Flip, ±10° rotation, brightness 0.2 |
| E2 | `dino_aug_*` | + FAS-Aug-lite (p 0.2) + PDA live-patch mask (p 0.2). Screen 11.51: dropped |
| E3 | `dino_apl_*` | E1 + Attention-weighted Patch Loss (rebased on E1 after E2 failed). Screen 8.26: not kept (patch tokens, L2-constrained softmax, CLS-attention weights) |
| E4 | `dino_proto_*` | Screen 9.51: not kept. E1 + bonafide-centric prototype loss (real features of every domain pulled to one prototype). Targets the "real faces rejected on new cameras" failure |
| E5a/b/c | `dino_lpft_*`, `dino_llrd_*`, `dino_lora_*` | screened 2026-11-30 (seed 0), **none kept**: mean held-out 7.66 / 9.51 / 8.06 vs E1 7.76; mean unseen 12.06 / 13.00 / 10.46 vs 10.44 (`results/compare_e5_seeds0.md`). E1 stays the recipe. |
| E6 | `dino_teacherL_*` (teacher), `dino_kd_*` (student) | ViT-L/14-reg4 teacher → ViT-B student distillation; screened 2026-12-01 (seed 0), **not kept**: student mean held-out 8.57 vs E1 7.76, mean unseen 11.21 vs 10.44; the ViT-L teacher itself 7.50 / 11.00, so model size is not the fix (`results/compare_e6_seeds0.md`) |

The following are fixed for every rung:
- 3 real + 3 spoof per source domain per step;
- 4,000 iterations;
- checkpoint and threshold chosen on source dev;
- video-level scoring.

**Screening:** each rung first runs the 5 LODO configs with seed 0 (`custom/queues/eN_<rung>_screen.txt`), about 1–1.5 h on 2 GPUs.
- **Primary score:** mean held-out HTER at the dev threshold.
- **Secondary scores:** mean HTER on the I/N/W unseen sets, and held-out AUC (`PY -m custom.compare`).
- **Keep rule:** a change stays only if the primary score improves by more than ~1.5 pp.
- **Promotion:** the best recipe gets the full protocol (`eN_<rung>_full.txt`: 5 LODO + production × 3 seeds).
- **Caveat:** choosing recipes on LODO test results adds mild selection bias. The real-world set stays untouched until a final model is frozen.

**FAS-Aug-lite** (`custom/fas_aug.py`) is our own implementation of the augmentation families in Cai et al. (IJCV 2024). The official repo has no license, so nothing was copied from it.
- **Capture noise, label kept:** motion blur, low resolution, JPEG, defocus/noise.
- **Attack simulations, relabelled spoof:** print (gamut + halftone), moiré, display (gamma, white point, glare, sub-pixel grid), recapture.

### Next experiments (planned 2026-11-26; start only when the user says so)
**Goal:** improve DINOv2 accuracy, especially on domains it has never seen, while keeping the model small enough for CPU or edge inference. The deployed model stays one ViT-B/14-reg4 (86M parameters, 22 GMACs per face). The order below is fixed.

**Rules for every step:**
- **Real-world set:** `datasets/realworld/` is never used for training, model selection or thresholds. It is never split, relabelled or changed in any way. It is scored once, on the final frozen model.
- **Keep rule:** a change is kept only if mean held-out HTER improves by more than 1.5 pp **and** mean unseen (I/N/W) HTER is not worse than the recipe it builds on.
- **GPUs:** GPU 1 keeps its 75 °C cap. If GPU 1 is busy, set `GPUS="0"` in `runs/queues/settings.sh` before starting.

#### Step 1: gentler fine-tuning (E5a/b/c)
DINOv2 beats FLIP on held-out lab datasets but loses on footage unlike its training data. The likely cause is that full fine-tuning overwrites DINOv2's general features. Each rung changes E1 in one way:

| rung | config prefix | change vs E1 |
|---|---|---|
| E5a | `dino_lpft_*` | LP-FT: train the head alone for 500 iterations, then the whole model with its own warmup (`dino.lp_iters: 500`) |
| E5b | `dino_llrd_*` | layer-wise lr decay 0.75: lower layers get smaller learning rates (`dino.llrd: 0.75`) |
| E5c | `dino_lora_*` | backbone frozen, LoRA r=8 on attention qkv/proj, lr 3e-4 (`dino.lora_r: 8`). For deployment the adapters are merged into the weights, so the size is unchanged. |

1. **Smoke-test the new code paths** (LP-FT and LoRA are not yet tested), about 5 min each:
   `PY -m custom.train --config custom/configs/dino_lpft_lodo_M.yaml --iters 600 --eval_every 300 --smoke --no_mlflow --out_dir <tmp>`
   Do the same for `dino_lora_lodo_M.yaml`. Check:
   - the loss is finite;
   - for LP-FT, the backbone lr is 0 before iteration 500.
2. **Screen:** 15 runs (3 rungs × 5 LODO targets, seed 0, interleaved by target), about 6–8 h on GPU 0 alone:
   `bash custom/scripts/resume.sh custom/queues/e5_finetune_screen.txt`
3. **Compare** with E1's seed-0 screen (7.76):
   `PY -m custom.compare --out compare_e5 --recipes "dino_ft (E1)=dino_ft_lodo_{T}" "dino_lpft (E5a)=dino_lpft_lodo_{T}" "dino_llrd (E5b)=dino_llrd_lodo_{T}" "dino_lora (E5c)=dino_lora_lodo_{T}"`
4. **Full protocol:** the best rung that passes the keep rule gets 5 LODO + production × 3 seeds, 18 runs:
   `bash custom/scripts/resume.sh custom/queues/e5<x>_<rung>_full.txt`
   If no rung passes, E1 stays the recipe.

#### Step 2: seed soup (weight averaging, no training)
- **What:** average the weights of the 3 seed models of the current recipe into **one** model. All three start from the same pretrained DINOv2 and move only a little during fine-tuning, so the average is a valid model that sits between them. It usually generalises better than any single seed, at the cost of one model at inference.
- **Threshold:** picked again on source dev for the averaged model.
- **Result (2026-11-30, `results/weight_avg_dino_ft.md`):** LODO mean held-out 8.24 vs 9.01 for the mean of the 3 single seeds (−0.77, below the 1.5 pp bar); mean unseen 10.91 vs 11.97 (better). Production soup: `runs/Production/dino_ft_soup_a100_production/seed0` (thr 0.832), unseen I/N/W 16.00 / 0.00 / 13.55 vs the current final seed2 16.50 / 0.00 / 18.71.
- **Decision (2026-12-01, by the user): the production soup is the DINOv2 production candidate**, replacing seed 2. Weights: `runs/Production/dino_ft_soup_a100_production/seed0/best.pth` (85.7M parameters, threshold 0.832; reloading it reproduces dev HTER 1.38). It has not been scored on the real-world set. At the final freeze, `custom/eval_realworld.py` must be pointed at it (today it scores `dino_ft_production` seeds 0–2).
- **Runs on** the winner of step 1, or on E1 if nothing passed (it needs the full 3-seed protocol). About 5 min of evaluation:
  `PY -m custom.weight_avg --rung <recipe>`. This scores the LODO soups and writes `results/weight_avg_<recipe>.md` with the comparison against the mean of the 3 single-seed models.
  `PY -m custom.weight_avg --rung <recipe> --protocol Production` builds the deployable soup.
- **Keep rule:** the same as above, against the mean of the 3 single-seed models.
- **Status:** an interrupted partial run on E1 exists (targets C and M only). WiSE-FT, which blends back toward the pretrained weights, hurt badly on C at alpha 0.6 and 0.4, so it is dropped. Only the plain soup (alpha 1.0) is in the plan.

#### Step 3: distillation from a ViT-L teacher (needs code; about 1 day of compute)
- **Teacher:** DINOv2 ViT-L/14-reg4 (`vit_large_patch14_reg4_dinov2.lvd142m`, 304M parameters) trained with the kept recipe, with `dino.grad_ckpt: true` and bf16.
  - One teacher per LODO target, trained on exactly that target's sources, so no teacher ever sees the held-out domain. Plus one production teacher.
  - Seed 0 only.
- **Student:** ViT-B/14-reg4 with the kept recipe, plus a distillation loss:
  CE + λ·T²·KL(softmax(teacher/T) ‖ softmax(student/T)), with T = 2 and λ = 1.
  - The teacher's logits are computed online (no grad) on the same augmented batch.
  - The teacher is used only during training. The deployed student keeps the ViT-B size and speed.
- **Code (added 2026-11-30, smoke-tested):**
  - `dino.teacher` (path to the matching teacher `best.pth`) and `dino.kd_T` in `custom/models_dino.py`. The teacher is frozen and loaded at the first training step. It is not part of the student's checkpoint (the student's `best.pth` holds 85.7M parameters). A student refuses to start if its teacher has no `results.json`, or if the teacher was trained on different sources.
  - Rungs `dino_teacherL` (E6t) and `dino_kd` (E6) in `make_configs.py`.
  - Queue `custom/queues/e6_distill_screen.txt`: 5 LODO teachers, then 5 students, then the production teacher.
  - Smoke test: teacher 2.2 it/s, 6.7 GB; student 4.0 it/s, 6.0 GB.
- **Run:** `bash custom/scripts/resume.sh custom/queues/e6_distill_screen.txt`. Started 2026-11-30.
- **Result (2026-12-01): not kept.** Mean held-out / mean unseen HTER: E1 7.76 / 10.44, ViT-L teacher 7.50 / 11.00, KD student 8.57 / 11.21. The teacher is no better than ViT-B on unseen data (worse on Replay in every split), so distillation had nothing to pass on. The teachers converge by ~2k steps, so more steps would not help either.
- **Compare:** `PY -m custom.compare --out compare_e6 --recipes "dino_ft (E1)=dino_ft_lodo_{T}" "ViT-L teacher (E6t)=dino_teacherL_lodo_{T}" "dino_kd (E6)=dino_kd_lodo_{T}"`
- **Screen:** 5 LODO × seed 0 against the recipe it builds on, with the same keep rule. The winner gets the full protocol and step 2's seed soup again.
- **Optional later:** the same distillation into ViT-S/14-reg4 (22M parameters, about 4× cheaper) for low-end CPUs.

#### After the last kept step
1. Freeze the model.
2. Export it to ONNX and check the benchmark again after any quantisation.
3. Score it **once** on the real-world set with `PY -m custom.eval_realworld`, against FLIP production seed 1 and the current DINOv2.

## Evaluation protocol
- Scores are video-level: the mean P(real) over each video's frames, as in FLIP.
- **Checkpoint and threshold are chosen on the source dev splits only.** The headline number is `HTER_devthr`.
- `HTER_eerthr` uses the test set's own EER threshold, as the official code does. It is reported only for comparison with published numbers, because it is optimistic.
- Also reported: AUC, EER, TPR@FPR=1%, and ISO 30107-3 APCER/BPCER/ACER at the dev threshold.

## Deviations from the official code (and why)
| Change | Reason |
|---|---|
| CLIP weights kept in fp32, bf16 autocast (`fp16_weights: false`) | The official code keeps CUDA weights in fp16, so Adam updates at lr=1e-6 mostly underflow. Set `fp16_weights: true` to reproduce the original behaviour. |
| Text-prompt views split with `replace=False` | With replacement, the official code's two "views" can overlap and be uneven. |
| Model selection on source dev, not on the target test set | Avoids test-set leakage. |
| Any number of source domains (`sources:` in the config) | Replaces the hard-coded src1..src5. |
| Saturation jitter clipped | The official code can overflow uint8. |

## Production models (frozen 2026-12-01)
- `deploy/FLIP/model.onnx` + `model.json` (production seed 1, thr 0.583) and `deploy/DINOv2/model.onnx` + `model.json` (production seed soup, thr 0.832). Export: `PY -m custom.export_production`, parity with PyTorch checked (max |Δp| < 1e-5 on CPU).
- Real-world set scored once with the ONNX files (`PY -m custom.eval_production --accuracy`): FLIP HTER 9.48, DINOv2 soup 12.10. Speed: `--speed`. Summary: `results/realworld/production/summary.md`.
- **Threshold calibration on the real-world set** (user request, 2026-12-01; `PY -m custom.calibrate_realworld`, `results/realworld/calibrated/summary.md`): 30 % of person/session groups for calibration, 70 % for test, 20 random splits. At the EER threshold from calibration, FLIP gets test HTER 10.34 and DINOv2 10.58, so the two are level. With at most 5 % of real faces rejected, FLIP lets fewer attacks through (13.8 % vs 18.4 %). With at most 5 % of attacks accepted, DINOv2 rejects fewer real faces (31 % vs 39 %). The real-world set is no longer untouched: future real-world numbers must use the 70 % test parts only.

## External baselines (2026-12-04)

Public pretrained anti-spoofing models scored with our pipeline (evaluation only, nothing trained).
Weights and cloned repos live in `external/` (git-ignored, about 9 GB); adapters are in `custom/external/adapters.py`.

```
PY -m custom.external.crops              # once: each model's own crop rule for CA / I / N / W
PY -m custom.eval_external               # nine public test sets -> external/eval/<model>/
PY -m custom.eval_external_realworld     # real-world set, 30/70 protocol, test parts only
PY -m custom.external.summary [--speed]  # results/external/summary.md
PY -m custom.analysis_free               # results/analysis_free.md (no-training checks on the DINOv2 gap)
```

Models: MiniFASNet (Silent-Face), hairymax (2), a ResNet-18 and a tiny ViT trained on CelebA-Spoof, the four
official FLIP-MCL MCIO 0-shot checkpoints (`docs/model_zoo.md`) and the four MVP-FAS Protocol 1 checkpoints.
C / M / O / L / S and the real-world set exist only as ready-made face crops, so wide-crop models are handicapped
there (`~` in the tables); `*` marks a dataset the model was trained on.
Main result: the official FLIP-MCL checkpoints reach AUC 97.2-97.6 / HTER 6.0-7.5 on the real-world test parts,
against 94.5 / 10.3 (our FLIP) and 94.4 / 10.6 (our DINOv2). The cause has not been tested yet.

## E7 robustness screen (2026-12-04): nothing kept

Seed-0 LODO screen, table in `results/compare_e7_seeds0.md`. Mean held-out / mean unseen HTER %:

| recipe | change | held-out | unseen I/N/W | kept |
|---|---|---|---|---|
| E1 dino_ft | (reference) | 7.76 | 10.44 | |
| E7a dino_tb2 | train only the last 2 blocks | 18.12 | 24.39 | no |
| E7b dino_q | low-quality augmentation (`aug.quality_p: 0.5`) | 11.36 | 13.08 | no |
| E7c dino_crop | crop jitter (`aug.crop_scale: [0.6, 1.0]`) | 10.10 | 9.30 | no (only change that helps unseen) |
| E7d dino_reg | label smoothing 0.1 + drop-path 0.1 | 11.37 | 15.35 | no |
| E0 FLIP | (reference) | 17.57 | 8.75 | |
| E7f flip_q | FLIP + low-quality augmentation | 19.21 | 10.98 | no |

## E8: why do the official FLIP-MCL checkpoints win on the real-world set? (started 2026-12-04)

Public sets do not show the gap (N/W AUC: ours 99.3, official 98.5-99.1), and the official "I left out" checkpoint
was trained on C, M, O + CelebA-Spoof only, a subset of our sources. So recipes are compared on a fixed
real-world development part: `python -m custom.rw_select --runs <protocol/run/seed>` (30 % of persons/sessions =
calibration groups of split 0; the other 70 % is not read and stays the judge; no training on either part).
- E8a `flip_cmoca_production` (queue `e8a_flip_cmoca.txt`): our FLIP recipe on C, M, O + CA only.
- Next suspect if E8a does not close the gap: data preparation (official = MTCNN detect + align, 2 frames per video).

### E8 results so far (2026-12-08), real-world development part (AUC / EER / TPR@FPR=1 %)

| model | seeds | mean AUC | mean EER | mean TPR@FPR=1 % |
|---|---|---|---|---|
| official FLIP-MCL, 4 checkpoints | – | 97.89 | 6.60 | 46.5 |
| production_fp16 (frozen recipe) | 0-2 | 96.04 | 8.86 | 23.3 |
| E8a flip_cmoca_production (C, M, O, CA only) | 0-1 | 94.05 | 13.18 | 32.6 |
| E8b production (fp32, 4000 it) | 0 | 96.65 | 8.11 | 33.4 |
| E8b production_fp32_i1500 (fp32, 1500 it) | 0-2 | 97.00 | 7.81 | 44.8 |
| E8c flip_align_fp32_i1500 (same, aligned crops) | 0-2 | 97.38 | 7.50 | 55.7 |

- The official checkpoints are fp32 (weights off the fp16 grid) and were saved at epoch 14 (~1400 it).
  fp32 + 1500 it beats the frozen fp16 recipe on all three seeds; 4000 it in fp32 drifts (I, W, CA thresholds).
- Aligned crops: `python -m custom.prep.align_faces` -> `datasets/processed/aligned_p037/` +
  `manifests_aligned_p037/`; config key `manifests: manifests_aligned_p037`. Helps on 2 of 3 seeds and at the
  strict operating point, but public W gets worse (HTER 6.7-12.3 -> 13.7-23.7) and aligning the incoming
  real-world image at test time hurts (AUC 94.5). C / M / O / L / S have no un-cropped frames, so their chips
  have a black surround. Our OULU source is face-masked (black background); dropping it does not help.
- No single source hurts: LODO checkpoints without C / M / O / L / S score 96.22 / 96.62 / 95.29 / 95.07 / 96.37.
