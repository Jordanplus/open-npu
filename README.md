# open-npu

English | [繁體中文](README.zh-TW.md)

Hands-on exploration of open-source NPUs: a survey of what exists, a virtual platform that runs image classification on one of them, and an architecture study that checks a cycle estimator against real RTL.

| Part | What it is | Status |
|---|---|---|
| [`docs/survey/`](docs/survey/) | Survey of 157 open-source NPU projects: strengths, weaknesses, licences and use cases. 28 are covered in detail | Done |
| [`vp/`](vp/) | Virtual platform: Arm Cortex-A53 (QEMU) + Google Coral NPU (instruction-set simulator), connected in SystemC/TLM-2.0 with qbox. Runs ResNet-8 on CIFAR-10 | Done |
| [`arch-explore/`](arch-explore/) | Gemmini RTL at 16×16 and 32×32 compared with SCALE-Sim estimates | RTL comparison, bandwidth estimates and HBM2 simulation done |

Most documents in this repository are written in Traditional Chinese.

## The survey

Download [the HTML report](docs/survey/2026-12-24_open_source_npu_survey.html) and open it in a browser. It is a single file, in Traditional Chinese, and a snapshot taken on 2026-12-24. No RTL was built or simulated for the survey.

## Image classification demo

```sh
QBOX_DIR=/path/to/qbox vp/run_demo.sh         # 10 images, about 10 s once built
QBOX_DIR=/path/to/qbox vp/run_regression.sh   # regression test, about 1.5 min
vp/run_demo.sh ~/cat.jpg=cat                  # your own image
```

The A53 firmware loads an image into the NPU, the NPU executes the compiled RISC-V program, and an interrupt tells the A53 to read the result back.

**Results.** The regression test passes all 14 items, including the `--full` component tests. For the first 100 CIFAR-10 test images, every output byte matches the TensorFlow Lite Micro reference, and 88 images are classified correctly. In the 10-image demo, 9 of 10 correct is the expected result.

**Requirements**

- macOS 15 or later on Apple Silicon. Other systems are not supported.
- Xcode Command Line Tools, `cmake`, `ninja`, `aarch64-elf-gcc`, `timeout`, and Python 3.11–3.13 for the reference outputs.
- A built [qbox](https://github.com/qualcomm/qbox), at `../qbox` or wherever `QBOX_DIR` points. We tested with v7.3.0 plus local modifications; an unmodified upstream build has not been tested.
- The first run downloads about 1 GB and uses about 4.6 GB, all inside `.work/`.

**This is a functional model, not RTL.** The `cycles` value it prints is an instruction count, so it says nothing about the speed of a real Coral NPU. See [`vp/README.md`](vp/README.md) for the memory map, test list and limitations.

## Architecture study

The question: how far can SCALE-Sim be trusted when comparing array sizes? The estimates were fixed first; the same matrix multiplications were then measured on Gemmini RTL with Verilator. Every RTL number passed an element-by-element check of the result.

| Matrix (M×K×N), weight-stationary, speed-up from 16×16 to 32×32 | RTL | SCALE-Sim |
|---|---|---|
| 128×128×128, compute only | 3.81× | 3.14× |
| 128×128×128, end to end, data in DRAM | 1.24× | 1.77× |
| 1×256×256 (similar to one-token LLM decode), compute only | 1.94× | 1.98× |
| 1×256×256, end to end, data in DRAM | 0.85× (slower) | 1.43× |

- **Raw SCALE-Sim numbers should not be used to compare array sizes.** Of 13 cases, only 5 have a compute speed-up within 10% of RTL. End to end, 3 cases even point in the wrong direction. A matching speed-up does not mean accurate cycles: for 1×256×256 the compute estimate is 2.8–2.9× the RTL value on both arrays, and the errors cancel.
- **The compute difference can be corrected.** Gemmini loads the next weight block while it computes the current one; SCALE-Sim does not overlap them. A formula with this overlap is within 8 cycles on the 26 main points, and within 4 cycles on 12 further points predicted before they were measured.
- **End-to-end gains depend on data movement.** The memory bus here carries only 8 bytes/cycle (4 GB/s at 500 MHz), and the 32×32 array is limited mainly by data movement. The 1×256×256 slowdown comes from a Gemmini DMA setting that lets the 32×32 array handle only one load command at a time; with equal settings the two arrays are equally fast.

**Memory bandwidth (formula estimates, 1 GHz and INT8 assumed).** For Llama 3 8B decode at batch 1, the array needs about as many bytes per cycle as its side length: 16 GB/s at 16×16 and 127 GB/s at 128×128. One HBM2 stack (256 GB/s peak) is therefore enough for one 128×128 array, but loading weights into the array becomes the limit: each step up in array size has 4× the PEs and runs decode only about 2× faster. See [`arch-explore/bandwidth/README.md`](arch-explore/bandwidth/README.md) (in Chinese).

**HBM2 simulation.** ONNXim now passes calibration against the same RTL, after two fixes: the time of the first weight load (set from the 16×16 and 32×32 RTL; assumed for larger arrays) and the memory addresses of convolutions. Llama 3 8B and ResNet-50 (INT8, 1 GHz assumed) have now been simulated on HBM2 and compared with the formula estimates.

- Decode runs about 2× faster per step in array size, as estimated: 2.1, 4.2, 8.3 and 16.5 tokens/s at batch 1 from 16×16 to 128×128.
- One HBM2 stack is enough for one 128×128 array: a second stack plus a DMA twice as wide makes the LLM less than 3% faster and ResNet-50 4–10% faster.
- A 512 KiB accumulator is enough (within 2.3% of 1 MiB). With 256 KiB and ONNXim's built-in tiling, a 512-token prefill is 17% slower; a different tiling removes that loss, so it is not evidence that a second stack is needed.
- With a 16-byte/cycle DMA, larger arrays do not speed up decode, as estimated. Prefill still improves up to 64×64.
- The formulas underestimated prefill: they left out softmax and assumed better reuse of on-chip data than ONNXim's tiling achieves.
- For ResNet-50, going from 64×64 to 128×128 helps by an amount that depends on how the hardware runs convolutions: 1.5× if weights are loaded once per kernel position, 2.3× if the kernel is flattened to fill the array (the formulas gave 2.4–2.7×).
- At 128×128, a 256-byte/cycle DMA suits both models: with 128, decode at batch 32 is 14% slower and ResNet-50 up to 12% slower.
- A 1 MiB scratchpad is enough with ONNXim's built-in tiling, except for a 2048-token prefill, which needs a different tiling. With 256 KiB the built-in tiling is 1.7–2.8× slower, but a different tiling with weights stored contiguously brings that to 1.00–1.11×. So these runs do not show that the hardware needs 1 MiB. They do not show that 256 KiB is enough either, because ONNXim does not model scratchpad bank conflicts.

Results for 64×64 and 128×128 have no RTL to check against. Absolute decode times are optimistic; prefill has errors in both directions. Convolution, attention and softmax timing has not been checked against RTL at any size. See [`arch-explore/onnxim/README.md`](arch-explore/onnxim/README.md) (in Chinese).

**Limits.** RTL was measured only at 16×16 and 32×32, so nothing is verified for larger arrays, and the end-to-end numbers do not apply to high-bandwidth designs such as HBM. Full results and causes are in [`arch-explore/README.md`](arch-explore/README.md) (Traditional Chinese).

## Project documents

| Document | Content |
|---|---|
| [`project-plan.md`](project-plan.md) | Goals, decisions, stages, directory layout |
| [`status.md`](status.md) | Current progress and next steps |
| [`toolchain.md`](toolchain.md) | Tools and versions |
| [`docs/data-structures.md`](docs/data-structures.md) | File formats passed between stages |

## Licence

Code written for this project is under the [MIT License](LICENSE). Files taken or adapted from other projects keep their original licence, as stated in their headers; for example, `vp/fw/npu/npu_resnet8.cc` and `vp/qbox-module/include/coralnpu_simulator.h` are Apache-2.0, and `vp/platform/base.lua` is BSD-3-Clause. Upstream versions and licences are listed in [`vp/README.md`](vp/README.md).
