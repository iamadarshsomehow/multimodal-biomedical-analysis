# ECG circuit: design and simulation

**Status: designed and simulated. Not built, not tested on a person, not a medical device.**
Building it is planned for Season 2. Every number below comes from `python scripts/ecg_circuit.py`
or from the AD8232 datasheet (Analog Devices, Rev. A).

## What it does

It turns the heart's signal, about one thousandth of a volt, into numbers a computer can read.

```mermaid
flowchart LR
  E[3 electrodes] --> R[Safety resistors] --> A[AD8232: x100, blocks slow drift] --> L[x4, reduces fast noise] --> C[Arduino Nano: 360 readings per second] --> S[ESP32 DevKit: sends over Wi-Fi] --> F[Laptop: digital filters] --> Q[Quality check] --> W[Warning light]
  A -. "electrode loose" .-> W
```

## Parts

The circuit is the datasheet's "cardiac monitor" (Figure 66) with one change: a lower second gain, because
the simulation showed that the standard gain cuts off tall beats.

| Part | Value | Why |
|---|---|---|
| AD8232 chip or ready-made module | supply 2.0 to 3.5 V | amplifier made for ECG |
| Series resistors, LA and RA | 180 kΩ each | limit current through the body |
| Series resistor, RL | 360 kΩ | same |
| Pull-up resistors, LA and RA | 10 MΩ each | show when an electrode falls off |
| High-pass filter | 10 MΩ, 10 MΩ, 1.4 MΩ, two 0.33 µF | removes slow drift |
| Low-pass filter (changed) | 1.1 MΩ, 1.1 MΩ, 2.2 nF (feedback), 5.6 nF (to REFOUT) | reduces fast noise |
| Second gain (changed) | 300 kΩ and 100 kΩ | 1 + 300 kΩ / 100 kΩ = 4 |
| Mid-voltage divider | 10 MΩ, 10 MΩ, 0.1 µF | puts the signal in the middle of the range |
| Right-leg feedback | 1 nF | cancels hum shared by all electrodes |
| Arduino Nano | classic 5 V, ATmega328P | measures at a steady rate |
| ESP32 DevKit | | Wi-Fi only; it does not measure |
| Level resistors | 1 kΩ and 2 kΩ | bring the Nano's 5 V signal down to 3.3 V |
| Supply capacitor | 100 µF and 0.1 µF | steadies the 3.3 V line during Wi-Fi bursts |

**Ready-made modules:** their gain is set by tiny soldered parts and may be close to the datasheet's 1100, so
they may clip tall beats. The lower gain needs those parts changed or our own board. A module is still fine
for a first test. Measure its gain and corners before trusting this table.

## Hand calculation

- Low corner: 10 / (2π · 10 MΩ · 0.33 µF) = 0.48 Hz
- High corner: 1 / (2π · 1.1 MΩ · √(2.2 nF · 5.6 nF)) = 41 Hz
- Gain: 100 × 4 = 400, so 1 mV at the skin becomes 0.4 V

The simulated circuit is 3 dB down at 0.42 Hz and 44 Hz, close to the design formulas.

## What the simulation found

Two real MIT-BIH recordings (119 from training, 223 from validation) were passed through the circuit
with 0.1 mV of 50 Hz hum added.

| Question | Datasheet gain 1100, Nano | **Our gain 400, Nano** |
|---|---|---|
| Smallest step at the electrodes | 2.9 µV | 8.1 µV |
| Range before clipping | ±1.5 mV | ±4.1 mV |
| Samples clipped, 119 / 223 | 3.6 % / 2.1 % | 0 % / 0 % |
| Beats found, 119 / 223 | 1987 of 1987 / 2596 of 2605 | 1987 of 1987 / 2595 of 2605 |

On the original recordings the same detector finds 1987 and 2595 beats, so our design loses none.

1. **Lower gain solves the clipping.** The price is a coarser step, 8.1 µV. The training recordings use 5 µV.
   A person with beats taller than 4.1 mV would still be clipped.
2. **Why the ESP32 does not measure.** Its accurate range ends at 2.45 V, so it still clips 1.5 % / 0.2 % of
   samples with the lower gain. The Nano uses the whole 0 to 3.3 V.
3. **The circuit alone does not remove mains hum.** At 50 Hz it still passes 60 % of what it passes at
   10 Hz. Short leads, battery power and a digital 50 Hz filter are needed.

![Gain of both designs, and a real recording with and without clipping](../paper/figures/ecg_circuit.png)

## Second simulation: part errors, noise, data link and the AI

Written by `python scripts/ecg_front_end.py FOLDER` into `results/ecg_front_end.json`. The long manuscript explains it with all formulas.

| Question | Answer |
|---|---|
| 2,000 imagined boards (1 % resistors, 10 % capacitors), 95 % range | gain 389 to 416, lower corner 0.39 to 0.47 Hz, upper corner 35 to 54 Hz |
| Noise added by the electronics | 3.2 µV at the electrodes; chip and converter contribute about equally |
| 100 mV of hum on the body, contacts differing by 20 kΩ | about 10 µV through the chip and 9 µV through the contacts |
| Data link, one simulated hour with 1 % of packets lost | every other reading in its place; light forced on for 25 % of beats |
| V beats recognised by the AI (five validation patients) | 92 % on the recording, 83 % behind the circuit, 93 % once the filter delays are undone |
| Beats called unusual by the quality check behind the circuit | 63 to 100 %, although the answers were as good as before |

1. **The filter delays slow parts of a beat more than fast ones.** That changes the shape of V beats and costs recognition. `undo_delay` in
   `front_end.py` takes the delay back. It was found on these same five patients.
2. **The quality check must learn "normal" from this circuit's own clean signals** before it is used behind it.
3. **Capacitors of 5 % or better** are worth it in the second stage; its upper corner reacts strongly to them.

The draft programs are in `firmware/`. They were compiled and run on a computer against imitation boards, never on a real board.

The simulation still leaves out converter non-linearity, electrode movement, radio noise and amplifiers at their limits.

## Wiring

**AD8232 to the boards**

| AD8232 pin | Goes to | Note |
|---|---|---|
| GND | common ground | joins the Nano's and ESP32's grounds |
| 3.3V | ESP32 `3V3` | never 5 V: the chip's limit is 3.5 V |
| OUTPUT | Nano `A0` | |
| LO+ | Nano `D10` | high means the positive electrode is loose |
| LO- | Nano `D11` | high means the negative electrode is loose |

**Between the boards**

| From | To | Note |
|---|---|---|
| ESP32 `3V3` | Nano `AREF` | call `analogReference(EXTERNAL)` before the first reading, or the chip can be damaged |
| Nano `D1` (TX) | 1 kΩ, then ESP32 `GPIO16` (RX2) | |
| ESP32 `GPIO16` | 2 kΩ to ground | with the 1 kΩ, turns 5 V into 3.3 V |
| battery 5 V | Nano `5V` and ESP32 `VIN` (or `5V`) | disconnect the battery before plugging in USB |

- Do not use the Nano's own 3.3 V pin: on many Nanos it works only while USB is connected.
- Disconnect the wire on Nano `D1` while uploading code, because USB uses the same pin.
- Pin names differ between ESP32 boards. Check the board's own diagram; on some, GPIO16 is already in use.
- Keep the AD8232 and its leads away from the ESP32's antenna.

Electrodes for a signal like lead II, which the AI learned from: the positive input at the lower left ribs,
the negative input below the right collarbone, the driven electrode at the lower right ribs. On modules
the wires are marked by colour or letter in different ways, so follow the input signs, not the colours.

Take 360 readings per second with a hardware timer, to match the training data. The converter must not
wait for the serial link, so send readings from a buffer. Number every packet: Wi-Fi can lose some, and the
laptop must show a gap as missing signal, not join the pieces.

## Safety

- **Battery power only.** Run both boards from one USB power bank that is not charging. With Wi-Fi, no cable
  joins the person to the laptop. Never attach electrodes while a USB cable is connected to either board.
- The largest steady fault current between two electrodes is 3.3 V / 360 kΩ = 9.2 µA. The datasheet asks
  for no more than 10 µA. IEC 60601-1 (2005, Table 3) allows 10 µA of direct current in normal use.
  If one fault put the 5 V supply on the electrodes, it would be 13.9 µA; the standard allows 50 µA with a
  single fault. Meeting these numbers does not make the circuit certified or safe in every fault.
- Do not use it on anyone with a pacemaker or other implant, during a storm, on broken skin, or with a
  defibrillator.
- An adult who understands the risks must be present. A qualified person should check the build first.
- Results are for learning only. They must never be used to judge anyone's health.

## Order of testing in Season 2

1. Check every resistor with a meter, with no electrodes attached.
2. Feed in a test signal from a battery-powered generator through a 1000:1 divider. Compare gain and corners
   with the simulation.
3. Pull off each lead and check that the loose-electrode signal turns the warning light on.
4. Compare the noise with Wi-Fi off and on, and count lost packets.
5. Play recorded heartbeats through the divider and repeat the beat count above.
6. Only then, with the teacher's agreement and any approval the institution needs, record from a volunteer.

## Not known until it is built

Real noise and hum, the module's true component values, how the AI does on a real signal from this circuit, and how often the loose-electrode signal gives false alarms.
