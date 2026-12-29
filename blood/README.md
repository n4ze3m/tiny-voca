# Tiny Voca in Blood

This experiment runs the released v1 model on one CPU thread. Blood handles
embeddings, duration prediction, the three transformer stacks, pitch, seeded
noise, pulse generation and both FFT filters. Matrix multiplication works on
eight frames at once using two four-lane SIMD vectors. It accumulates in
float64 and rounds at the same points as the JS float32 arrays.

The Node driver reuses the [JS runtime](../js/README.md) for GGUF loading,
English phonemization, sentence splitting and WAV writing. It passes unpacked
weights and phoneme batches to a native child process through temporary files.
Use the driver with a trusted v1 JS GGUF. The binary expects this private
layout and assumes valid sizes. It supports F2 and M2 at default pitch and
speed. There is no standalone Blood text frontend.

## Run on Linux

From this directory with Blood 0.0.26, Clang 18 and Node 24 on the sandbox,
use the same tiny-voca-js.gguf as the JS demo.

```sh
blood check
blood lint
blood test
blood build -o synth
node run.mjs ../js/tiny-voca.gguf F2 hello.wav "Hello! This is tiny voca."
taskset -c 0 node run.mjs ../js/tiny-voca.gguf
```

The last command runs the comparison. It pins both processes to one logical
CPU. Each runtime warms up on the first case three times. The driver then
takes the median of three synthesis calls per sentence and voice and sums
those medians. It compares the last float32 output for each pair before WAV
limiting and fails on a length mismatch, nonfinite error or peak absolute
error of 0.001 or more.

The timer starts with weights and tokens in memory and stops when the audio
is ready. It includes noise generation. It excludes process startup, loading,
phonemization, temporary files and WAV encoding. For a short command-line
request those costs can be substantial.

## Boat measurement

One Linux x86-64 Boat small sandbox, AMD EPYC, Blood 0.0.26 release build
with Clang 18.1.3 and Node 24.22.1. Both used the same GGUF (SHA-256
`8436ad1c9b57c3533c925588a1b3563f906079a89c081ac0bec9f31ad6e28653`)
and the 10 JS test sentences in both voices, seed zero.

| Runtime | Time for 79.2 seconds of audio | Times real time |
| --- | ---: | ---: |
| Blood | 4.102 s | 19.31 |
| Node | 16.590 s | 4.77 |

Blood was 4.04 times faster in this run. All 20 lengths matched. Across
1,900,800 samples, peak absolute difference was 3.58e-7 and RMS difference
was 7.65e-9. Timings on a shared VM can vary.
