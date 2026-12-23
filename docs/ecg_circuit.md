# ECG circuit: design and simulation

**Status: designed and simulated. Not built, not tested on a person, not a medical device.**
Building it is planned for Season 2. Every number below comes from `python scripts/ecg_circuit.py`
or from the AD8232 datasheet (Analog Devices, Rev. A).

## What it does

It turns the heart's signal, about one thousandth of a volt, into numbers a computer can read.

```mermaid
flowchart LR
  E[3 electrodes] --> R[Safety resistors] --> A[AD8232: x100, blocks slow drift] --> L[x11, blocks fast noise] --> C[Converter, 360 readings per second] --> F[Digital filter 0.5 to 40 Hz] --> Q[Quality check] --> W[Warning light]
  A -. "electrode loose" .-> W
```

## Parts (datasheet Figure 66, "cardiac monitor")

| Part | Value | Why |
|---|---|---|
| AD8232 chip or ready-made module | supply 2.0 to 3.5 V | amplifier made for ECG |
| Series resistors, LA and RA | 180 kΩ each | limit current through the body |
| Series resistor, RL | 360 kΩ | same |
| Pull-up resistors, LA and RA | 10 MΩ each | show when an electrode falls off |
| High-pass filter | 10 MΩ, 10 MΩ, 1.4 MΩ, two 0.33 µF | removes slow drift |
| Low-pass filter | 1 MΩ, 1 MΩ, 1.5 nF, 10 nF | removes fast noise |
| Second gain | 1 MΩ and 100 kΩ | 1 + 1 MΩ / 100 kΩ = 11 |
| Mid-voltage divider | 10 MΩ, 10 MΩ, 0.1 µF | puts the signal in the middle of the range |
| Right-leg feedback | 1 nF | cancels hum shared by all electrodes |

Ready-made modules often use other values. Measure a module's own corners before trusting the table.

## Hand calculation

- Low corner: 10 / (2π · 10 MΩ · 0.33 µF) = 0.48 Hz
- High corner: 1 / (2π · 1 MΩ · √(1.5 nF · 10 nF)) = 41 Hz
- Gain: 100 × 11 = 1100, so 1 mV at the skin becomes 1.1 V

The simulated circuit is 3 dB down at 0.43 Hz and 44 Hz, close to the design formulas.

## What the simulation found

Two real MIT-BIH recordings (119 from training, 223 from validation) were passed through the circuit
with 0.1 mV of 50 Hz hum added.

| Question | Arduino Uno (10 bit, 3.3 V reference) | ESP32 (12 bit) |
|---|---|---|
| Smallest step at the electrodes | 2.9 µV | 0.73 µV |
| Range before clipping | -1.50 to +1.50 mV | -1.36 to +0.73 mV |
| Samples clipped, 119 / 223 | 3.6 % / 2.1 % | 5.7 % / 4.9 % |
| Beats found, 119 / 223 | 1987 of 1987 / 2596 of 2605 | 1987 of 1987 / 2605 of 2605 |

1. **The gain is too high for some people.** Tall beats hit the limit and get flat tops. The beat is still
   found, but its shape is damaged, and the AI judges shape. In Season 2 the second gain should be
   lowered: the same datasheet uses a total gain of 400 in its portable monitor (Figure 68).
2. **An ESP32 wastes half its range.** Its accurate range ends at 2.45 V, but the signal rests at
   1.65 V. Rest the signal near 1.3 V, or use a separate converter.
3. **The circuit alone does not remove mains hum.** At 50 Hz it still passes 60 % of what it passes at
   10 Hz. Short leads, battery power and a digital 50 Hz filter are needed.

The simulation leaves out part tolerances, chip noise, converter non-linearity and electrode movement.

## Wiring

| AD8232 module pin | Arduino Uno | ESP32 | Note |
|---|---|---|---|
| GND | GND | GND | |
| 3.3V | 3.3V | 3V3 | never 5 V: the chip's limit is 3.5 V |
| OUTPUT | A0 | GPIO 34 | |
| LO+ | 10 | 32 | high means LA is loose |
| LO- | 11 | 33 | high means RA is loose |
| - | AREF to 3.3V | - | then `analogReference(EXTERNAL)` before any reading |

Electrodes for a signal like lead II, which the AI learned from: the positive input at the lower left ribs,
the negative input below the right collarbone, the driven electrode at the lower right ribs. On modules
the wires are marked by colour or letter in different ways, so follow the input signs, not the colours.

Take 360 readings per second with a hardware timer, to match the training data. The converter must not
wait for the USB link, so send readings from a buffer.

## Safety

- **Battery power only.** Run the laptop on its battery with the charger unplugged, and connect nothing
  else that is plugged into the wall.
- The largest steady fault current between two electrodes is 3.3 V / 360 kΩ = 9.2 µA. The datasheet asks
  for no more than 10 µA. IEC 60601-1 (2005, Table 3) allows 10 µA of direct current in normal use.
  Meeting this one number does not make the circuit certified or safe in every fault.
- Do not use it on anyone with a pacemaker or other implant, during a storm, on broken skin, or with a
  defibrillator.
- An adult who understands the risks must be present. A qualified person should check the build first.
- Results are for learning only. They must never be used to judge anyone's health.

## Order of testing in Season 2

1. Check every resistor with a meter, with no electrodes attached.
2. Feed in a test signal from a battery-powered generator through a 1000:1 divider. Compare gain and corners
   with the simulation.
3. Pull off each lead and check that the loose-electrode signal turns the warning light on.
4. Play recorded heartbeats through the divider and repeat the beat count above.
5. Only then, with the teacher's agreement and any approval the institution needs, record from a volunteer.

## Not known until it is built

Real noise and hum, part tolerances, the module's true component values, how the AI does on this circuit's
signal, and how often the loose-electrode signal gives false alarms.
