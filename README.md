# AdderNet 2.0 accelerator in Vivado HLS

This is my independent reproduction of [AdderNet 2.0](https://doi.org/10.1145/3649329.3658487) (Zhang et al., DAC 2024) for ResNet-20 on CIFAR-10. AdderNet replaces the multiplications of a CNN with sums of absolute differences (SAD), so most of the network needs only additions and subtractions. The design uses 6-bit integers with activation-oriented quantization (AOQ) and fused bias removal (FBR) from the paper.

I built five versions of the accelerator for the FPGA on the KV260 board (`xczu5ev`) at 200 MHz. Each version starts from the previous one, and v3 and v4 differ only in the adder tree, so LUTs and DSPs can be compared directly. The full explanation is in the [report](docs/report.pdf).

This is not the official implementation. The model code and the checkpoint belong to the authors of the paper, so they are not included here.

## Results

| | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|
| Main change | 256 SADs per cycle | 1,024 SADs per cycle | Buffers moved to block RAM | Adder trees in DSPs | 8 additions per DSP in the first level |
| LUT | 18,752 | 51,038 | **32,140** | 35,853 | 36,402 |
| DSP | 89 | 135 | **135** | 322 | 300 |
| BRAM36 | 18.5 | 19 | **79** | 79 | 79 |
| Slack at 200 MHz | +0.165 ns | +0.042 ns | **+0.084 ns** | +0.054 ns | +0.142 ns |
| Time per image | 1.021 ms | 0.333 ms | **0.333 ms** | 0.333 ms | 0.333 ms |
| Power | 0.731 W | 1.227 W | **1.139 W** | 1.368 W | 1.372 W |
| Energy per image | 0.75 mJ | 0.41 mJ | **0.38 mJ** | 0.46 mJ | 0.46 mJ |

| Accuracy on 10,000 test images | |
|---|---|
| Floating-point model | 91.82% |
| 6-bit integer model | 90.85% |
| 6-bit result in the paper | 90.52% |

- **v3 is the best version.** It is three times faster than v1 and needs about half the energy per image.
- **DSP blocks did not help in this HLS flow.** v4 runs at the same speed as v3, but it uses 12% more LUTs and 20% more energy. About two thirds of the extra power is in the DSP blocks themselves.

### How to read these numbers

- I have not run the design on a board. Resources and timing are from Vivado after place and route of the accelerator alone (out of context).
- The time per image is from RTL co-simulation of one image.
- Power is a Vivado estimate that uses the switching activity of a gate-level simulation. The default estimate was not reliable for these designs. The co-simulation and power runs used test data from an earlier checkpoint with the same layers and hardware.
- Accuracy is from the Python integer model. The C code of all five versions gives the same outputs as this model on 200 test images.
- Small rounding changes move the accuracy by about 0.4 points, so the result matches the paper and does not beat it.

## Repository

```
python/     integer model, calibration, evaluation and export of the test data
hls/        HLS source of the five versions, testbenches and Vivado scripts
results/    synthesis, co-simulation, utilization, timing and power reports of each version
docs/       report
```

## Quick test without the checkpoint

This test uses a network with random weights. It checks that the HLS code gives exactly the same outputs as the Python model. You need Python with NumPy and PyTorch, `g++`, and the header files of Vivado HLS 2019.1.

```bash
pip install -r requirements.txt
cd python
python random_test.py 20
cd ../hls
g++ -O2 -I src -I <Vivado>/2019.1/include src/tb.cpp src/addernet_v3.cpp -o tb
./tb data/random 20
```

The last line should show `mismatches=0`. The accuracy has no meaning here, because the weights are random.

## Full flow

**1. Python.** This part needs the original AdderNet code, the checkpoint and CIFAR-10. Set their locations first:

```bash
export ADDERNET_DIR=/path/to/AdderNet              # contains resnet20.py and data/cifar-10-batches-py
export ADDERNET_MODEL=/path/to/checkpoint.pth
cd python
python check_fp32.py                                             # 91.82%
python calibrate.py 6                                            # uses training images only
python search_steps.py 6                                         # writes deltas_int6.json
python evaluate.py --bits 6 --deltas deltas_int6.json --ofw 11   # 90.85%
python export_hls.py --bits 6 --ofw 11 --deltas deltas_int6.json
```

**2. HLS and Vivado 2019.1.** Replace `v3` with any version from `v1` to `v5`:

```bash
cd hls
vivado_hls -f run_hls.tcl v3    # C simulation, synthesis and co-simulation
sh run_vivado.sh v3             # place and route
sh pwr.sh v3                    # power from gate-level simulation
```

Set `HLS_DATA=random` before the first command to use the random network. The shell scripts were written for Git Bash on Windows, and `VIVADO` can point to another installation folder.

## Citation

If you use the AdderNet 2.0 method, please cite the original paper:

```bibtex
@inproceedings{zhang2024addernet2,
  author    = {Zhang, Y. and Kailani, O. A. and Zhao, W.},
  title     = {{AdderNet 2.0}: Optimal {FPGA} Acceleration of {AdderNet} with Activation-Oriented Quantization and Fused Bias Removal based Memory Optimization},
  booktitle = {Proceedings of the 61st ACM/IEEE Design Automation Conference (DAC)},
  year      = {2024},
  doi       = {10.1145/3649329.3658487}
}
```

## Acknowledgment

I thank Prof. Yunxiang Zhang (AI4EDGE Lab, University of Arkansas at Little Rock) for sharing the model code and checkpoint and for suggesting the comparison between LUTs and DSPs.

**Author:** Rohan Kiani, COMSATS University Islamabad
