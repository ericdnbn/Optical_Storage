# Optical Storage

A physics-based optical simulation framework for designing three-dimensional fused silica structures that transform incident light into desired projected images.

The long-term objective of this project is to investigate whether engineered volumes of fused silica can preserve information for extremely long periods of time by encoding optical structures directly within glass. Inspired by recent advances in femtosecond laser writing and long-term optical storage, this simulator explores the inverse problem: determining the internal optical structure required to produce a desired output when illuminated.

---

## Motivation

Digital storage technologies have relatively short lifetimes compared to the timescales over which human knowledge may need to be preserved.

Fused silica has demonstrated exceptional chemical stability, thermal resistance, radiation hardness, and optical transparency over geological timescales. Rather than treating fused silica as passive storage media, this project investigates whether its internal optical properties can be computationally engineered to reproduce arbitrary information when illuminated.

Ultimately, the goal is to develop a computational pipeline capable of:

- Designing optical volumes computationally
- Optimizing internal refractive index modifications
- Simulating light propagation through those volumes
- Producing manufacturing instructions for femtosecond laser writing

---

## Current Capabilities

The simulator currently supports:

- Three-dimensional voxelized optical volumes
- Sphere geometry with configurable physical dimensions
- User-defined voxel resolution
- Padding around optical volumes for wave propagation
- Angular spectrum wave propagation
- Automatic differentiation using PyTorch
- Gradient-based optimization using Adam
- Performance mapping across projection distances
- Modular loss functions
- Experiment logging
- Visualization of optimization progress
- Modular project architecture for future optical geometries

---

## Project Architecture

```
optics/

    propagation.py
        Wave propagation algorithms

    volume.py
        Optical volume abstractions
        (Volume, Sphere)

    targets.py
        Target image generation

    loss.py
        Optimization loss functions

    visualization.py
        Plotting and diagnostics

    performance.py
        Projection analysis across distances

    logger.py
        Automatic experiment logging
```

---

## Current Optimization Pipeline

1. Construct a physical optical volume.
2. Initialize trainable optical parameters.
3. Simulate coherent light propagation through the volume.
4. Compare the projected intensity against a target image.
5. Compute differentiable loss functions.
6. Backpropagate gradients through the optical simulation.
7. Update the optical field using gradient descent.
8. Repeat until convergence.

---

## Current Physical Model

Current assumptions include:

- Monochromatic coherent illumination
- Scalar wave optics
- Angular spectrum propagation
- Phase modulation inside fused silica
- Fourier optics between propagation steps

The simulator is currently transitioning from optimizing phase directly to optimizing refractive index perturbations, providing a more physically realistic representation of laser-written fused silica.

---

## Future Roadmap

### Optical Physics

- Refractive index optimization (Δn)
- Broadband illumination
- Sunlight simulation
- Polarization
- Multiple propagation algorithms
- Partial coherence

### Geometry

- Cubes
- Cylinders
- Arbitrary CAD geometries
- Imported meshes

### Optimization

- Arbitrary image targets
- Multi-resolution optimization
- Sparse parameterizations
- GPU acceleration
- Distributed optimization

### Manufacturing

- Femtosecond laser path generation
- Manufacturing constraints
- Laser exposure simulation

### Long-Term Vision

The ultimate goal is to develop a computational design environment capable of translating human knowledge into physically manufacturable optical structures inside fused silica.

Rather than storing information digitally, the objective is to encode it directly into engineered glass volumes whose optical response can reconstruct stored information when illuminated.

---

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib

---

## Status

This project is under active development.

The current focus is building a modular, physics-based simulation framework before scaling to larger optical volumes and cloud GPU infrastructure.