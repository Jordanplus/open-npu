# open-npu

English | [繁體中文](README.zh-TW.md)

Hands-on exploration of open-source NPUs: a survey of what exists, a virtual platform that runs image classification on one of them, and an architecture study that checks a cycle estimator against real RTL.

| Part | What it is | Status |
|---|---|---|
| [`docs/survey/`](docs/survey/) | Survey of 157 open-source NPU projects: strengths, weaknesses, licences and use cases. 28 are covered in detail | Done |
| [`vp/`](vp/) | Virtual platform: Arm Cortex-A53 (QEMU) + Google Coral NPU (instruction-set simulator), connected in SystemC/TLM-2.0 with qbox. Runs ResNet-8 on CIFAR-10 | Done |
| [`arch-explore/`](arch-explore/) | Gemmini RTL at 16×16 and 32×32 compared with SCALE-Sim estimates | In progress. Estimates are ready; no RTL cycle counts yet |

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

The question: how far can SCALE-Sim be trusted when comparing array sizes? The estimates were fixed before any RTL measurement:

| Matrix (M×K×N), weight-stationary, compute only | 16×16 | 32×32 | Estimated speed-up |
|---|---|---|---|
| 128×128×128 | 11,136 cycles | 3,552 cycles | 3.14× |
| 1×256×256 (similar to one-token LLM decode) | 12,032 cycles | 6,080 cycles | 1.98× |

These are SCALE-Sim estimates, not measurements. See [`arch-explore/scalesim/README.md`](arch-explore/scalesim/README.md) for the method and [`arch-explore/gemmini/README.md`](arch-explore/gemmini/README.md) for the RTL environment.

## Project documents

| Document | Content |
|---|---|
| [`project-plan.md`](project-plan.md) | Goals, decisions, stages, directory layout |
| [`status.md`](status.md) | Current progress and next steps |
| [`toolchain.md`](toolchain.md) | Tools and versions |
| [`docs/data-structures.md`](docs/data-structures.md) | File formats passed between stages |

## Licence

Code written for this project is under the [MIT License](LICENSE). Files taken or adapted from other projects keep their original licence, as stated in their headers; for example, `vp/fw/npu/npu_resnet8.cc` and `vp/qbox-module/include/coralnpu_simulator.h` are Apache-2.0, and `vp/platform/base.lua` is BSD-3-Clause. Upstream versions and licences are listed in [`vp/README.md`](vp/README.md).
