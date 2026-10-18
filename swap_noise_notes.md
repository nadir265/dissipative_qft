# SWAP Noise Notes

This note summarizes where the `Swap` gates appear in the implemented circuits and why they are affected by the noise model in the current code.

## 1. Where the SWAP gates are added

File: `src/quantum_algorithms.py`

QFT constructor:

```python
for q in range(n // 2):
    self.gates.append(Swap(n, q, n - q - 1))
```

This appears at:
- `src/quantum_algorithms.py:23`

IQFT constructor:

```python
for q in range(n // 2):
    self.gates.append(Swap(n, q, n - q - 1))
```

This appears at:
- `src/quantum_algorithms.py:60`

Meaning:

```python
# Both QFT and IQFT append explicit Swap gates to the gate list.
# Therefore Swap is not just an abstract relabeling step in this code.
# It is represented as a concrete gate object inside self.gates.
```

## 2. Where noise is applied to every gate in the circuit

File: `src/quantum_algorithms.py`

QFT execution loop:

```python
for gate in decorator(self.gates):
    if self.noise_model is not None:
        gate = self.noise_model(gate)
    state = gate(state)
```

This appears at:
- `src/quantum_algorithms.py:30-33`

IQFT execution loop:

```python
for gate in decorator(self.gates):
    if self.noise_model is not None:
        gate = self.noise_model(gate)
    state = gate(state)
```

This appears at:
- `src/quantum_algorithms.py:67-70`

Meaning:

```python
# Every object in self.gates is passed through self.noise_model(gate).
# Since Swap objects are part of self.gates, they are also passed through the noise model.
# There is no branch here that excludes Swap from noise.
```

## 3. Why the noise model also affects SWAP

File: `src/noise_models.py`

NoiseModel wrapper:

```python
def __call__(self, gate):
    quantum_channel = gate

    if self.hermitian_noise is not None:
        self.hermitian_noise.set_gate(gate)
        noise_channel = self.hermitian_noise
    else:
        noise_channel = IdentityChannel()

    if self.kraus_map is not None:
        self.kraus_map.set_gate(gate)
        noise_channel = DilutedChannel(noise_channel, self.kraus_map, self.delta)

    quantum_channel = ConcatChannel(noise_channel, quantum_channel)

    return quantum_channel
```

This appears at:
- `src/noise_models.py:22-35`

Meaning:

```python
# Whatever gate is passed into NoiseModel.__call__ gets wrapped as
# noisy_gate = noise_channel followed by the original gate.
# Since Swap can be passed in, Swap also becomes noisy.
# There is no condition such as `if isinstance(gate, Swap): skip noise`.
```

## 4. No special exemption for SWAP in the basic noise classes

File: `src/noise_models.py`

HermitianNoise:

```python
def set_gate(self, gate):
    pass
```

KrausMap:

```python
def set_gate(self, gate):
    pass
```

Meaning:

```python
# In the time-correlation notebook path, the default HermitianNoise and KrausMap
# do not inspect the gate type and do not exclude Swap.
# So Swap receives the same generic noise treatment as any other gate.
```

## 5. Important caveat

There is one separate gate-aware class later in the file:

```python
class GateWiseHermitianNoise:
    ...
    def set_gate(self, gate):
        if hasattr(gate, "p"):
            target_qubits = [gate.q, gate.p]
        else:
            target_qubits = [gate.q]
```

Meaning:

```python
# This class adapts the noise unitary to one-qubit vs two-qubit gates.
# Since Swap has attributes q and p, it would also be treated as a two-qubit gate here.
# So even in the gate-aware variant, Swap is still not automatically perfect.
```

## 6. Bottom line

```python
# In the current implementation, Swap gates are explicit members of the circuit.
# The circuit execution loop sends every gate through self.noise_model(gate).
# NoiseModel.__call__ wraps any given gate with noise.
# Therefore Swap gates are noisy unless the code is explicitly changed to exempt them.
```

## 7. If the intended model assumes perfect SWAPs

Then the code does not currently match that assumption.

A faithful implementation would need an explicit exclusion, for example at the circuit level or inside `NoiseModel.__call__`, such as:

```python
# if isinstance(gate, Swap):
#     return gate
```

or an equivalent policy that skips noise insertion for Swap gates.
