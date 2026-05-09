# Converting Spiking Vocos to Rust

This document details the architectural plan for porting the `Spiking-Vocos` project (currently located in `py/`) to Rust, and tightly integrating it with the custom SNN framework provided in `crates/snn`.

## Architecture Overview

The ultimate goal is to create an end-to-end Text-to-Speech (TTS) SNN pipeline entirely in Rust. This pipeline acts as a bridge between the two existing implementations by dividing the process into two major steps:

1. **Acoustic Model**: Converting Text/Phonemes into Acoustic Features.
2. **Vocoder (Spiking Vocos)**: Converting Acoustic Features into Audio Waveforms.

By doing both in Rust, we can benefit from the high performance, memory safety, and ultra-low energy consumption optimizations designed in the `mini-snn` crates.

---

## Part 1: Acoustic Model (Text to Acoustic Features)

The acoustic model represents the first half of the TTS pipeline. This component will be built using the Rust SNN primitives (`crates/snn/src/neuron.rs`, `synapse.rs`, `hub.rs`).

### Core Components:
- **Input Encoding**: Text or phonemes need to be embedded and translated into spike trains. This can be achieved by utilizing `crates/snn/src/embedding.rs` or directly injecting spike currents into an input layer of the SNN `Hub`.
- **SNN Processing**: The `Hub` structure (`Hub::tick_and_observe`, `Hub::inject_current`) will simulate the temporal dynamics required to extract acoustic features.
- **Neuromodulation**: The `Neuromodulators` config within the `Hub` (dopamine, serotonin, etc.) can be used to control the learning rate and threshold adaptations dynamically while training or inferencing the acoustic map.
- **Output Decoding**: The final layer's membrane potentials (or spike rates) will represent the extracted acoustic features (e.g., mel-spectrograms). This aligns perfectly with the input expected by the Spiking Vocos vocoder.

---

## Part 2: Vocoder (Acoustic Features to Waveform)

The Python implementation (`py/vocos`) uses PyTorch and SpikingJelly to implement an energy-efficient vocoder (Spiking Vocos) converting acoustic features to waveform. This will be completely rewritten in Rust.

### Core Conversion Tasks:

1. **Spiking ConvNeXt Block to Rust**:
   - The Python code uses a `SpikingConvNeXtBlock` that relies on 1D Depthwise Convolutions, LayerNorm, and Parametric LIF (Leaky Integrate-and-Fire) Nodes.
   - We must recreate these 1D Convolutions in Rust (likely utilizing a library like `candle` or `tch-rs`, or building a custom convolution pass tailored for sparse SNN outputs).
   - The Parametric LIF nodes used for generating spikes (`ParametricLIFNode(v_threshold=1.0)`) will be mapped to the `NeuronState` logic in `crates/snn/src/neuron.rs` (using the Izhikevich model ODEs or adapting it to a pure LIF variant).

2. **Temporal Shift Module (TSM)**:
   - The TSM module (as seen in `spiking_modelsv3_TSM.py`) splits feature channels and shifts them temporally (past, present, future) to enhance temporal modeling without extra computational overhead.
   - This translates to a simple memory-offset array manipulation in Rust. When dealing with multidimensional arrays (`[T, B, C, L]`), we will use Rust slices to shift the past/future channel data backward and forward across time steps.

3. **Membrane Output Layer**:
   - The final output layer in the Vocos backbone integrates the membrane potentials across time steps with a fixed exponential decay (`torch.pow(0.9, arr)`).
   - In Rust, this will be implemented as a simple time-weighted sum over the output array buffers.

4. **Waveform Generation (ISTFT Head)**:
   - The Vocos architecture typically employs an ISTFT (Inverse Short-Time Fourier Transform) head to convert the final continuous feature maps back into raw audio waveforms.
   - We will need an FFT/ISTFT library in Rust (like `rustfft`) to convert the SNN output into the final audio samples.

---

## Integration Plan (Bridging the Two)

The output of the Acoustic Model (Rust SNN `Hub` output features) will flow directly into the Spiking Vocos (Rust port).

**Data Flow:**
1. Text/Phoneme Input → `mini-snn` Hub (Acoustic Model)
2. `Hub` processes spikes over `T` time steps → outputs `[Batch, Channels, Length]` continuous acoustic features (or direct spike rates).
3. The acoustic features are converted to an initial membrane potential for the Vocoder.
4. The Spiking Vocos Backbone (Rust port) applies `SpikingConvNeXtBlock` with `TSM` over `snn_timestep` iterations.
5. The `MembraneOutputLayer` integrates the potentials.
6. The ISTFT Head reconstructs the continuous waveform.

## Implementation Steps
1. **Dependency setup**: Add necessary matrix/tensor manipulation crates (e.g., `ndarray` or `candle-core`) to `Cargo.toml`. Add `rustfft` for the ISTFT head.
2. **Translate TSM and SNN Layers**: Implement the basic mathematical operations of `TemporalShift` and `MembraneOutputLayer` in Rust.
3. **Migrate ConvNeXt Logic**: Create a new module inside the Rust workspace (e.g., `crates/vocoder`) to house the port of the SpikingConvNeXtBlock. Integrate it with `crates/snn` nodes.
4. **End-to-End Pipeline**: Write the main bridge struct that orchestrates the flow from `Acoustic SNN` -> `Feature Buffer` -> `Spiking Vocoder SNN` -> `Waveform`.
5. **Testing**: Port over unit tests from `py/` (or create new ones) to ensure the Rust port outputs match the PyTorch equivalents computationally.
