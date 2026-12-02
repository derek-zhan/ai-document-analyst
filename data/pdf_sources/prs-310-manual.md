# PRS-310 Pressure Sensor - Installation and Operation Manual
Document: OML-MAN-310 | Revision D | Issued 2025-11-20
Orbis Metrology Labs

## 1. Description
The PRS-310 is an industrial pressure sensor with a 4-20 mA output for continuous monitoring of hydraulic and process lines. It uses a stainless steel diaphragm and a piezoresistive sensing element.

## 2. Specifications

| Parameter                | Value                                  |
|--------------------------|----------------------------------------|
| Pressure range           | 0 to 350 bar                           |
| Accuracy                 | ±0.1% of full scale (±0.35 bar)        |
| Calibration interval     | 24 months                              |
| Output                   | 4-20 mA, 2-wire                        |
| Supply voltage           | 12 to 30 V DC                          |
| Maximum overpressure     | 525 bar (1.5 × full scale)             |
| Burst pressure           | 1050 bar (3 × full scale)              |
| Response time            | under 5 ms                             |
| Process temperature      | -20 to 85 °C                           |
| Process connection       | G 1/2" male                            |
| Ingress protection       | IP67                                   |
=== PAGE ===
## 3. Installation
1. Depressurize the line before installation.
2. Fit a new bonded seal and tighten the sensor to 25 N·m. Do not exceed 30 N·m.
3. In hydraulic systems with pressure spikes, install snubber SNB-310 upstream of the sensor.
4. Connect the 2-wire loop: terminal 1 (+) to supply, terminal 2 (-) to the input of the receiving instrument.
5. Mount the sensor with the connector pointing downwards to avoid water ingress.

## 4. Zero and span adjustment
The sensor has two potentiometers under the cover screw: Z (zero) and S (span). Adjust only during calibration, against a reference calibrator with at least four times better accuracy.
- Zero: with the sensor vented, turn Z until the output reads 4.000 mA.
- Span: at full scale (350 bar), turn S until the output reads 20.000 mA.
- Repeat zero and span until both are within ±0.005 mA.
=== PAGE ===
## 5. Troubleshooting

| Symptom                      | Likely cause                           | Action                                         |
|------------------------------|----------------------------------------|------------------------------------------------|
| Output 0 mA                  | Open loop or wiring fault              | Check wiring and supply voltage.               |
| Output fixed at 3.6 mA       | Internal sensor fault                  | Replace the sensor.                            |
| Output above 21 mA           | Overrange (pressure above 350 bar)     | Check the process; inspect for overpressure.   |
| Large zero offset            | Diaphragm damage after overpressure    | Remove from service; calibrate or replace.     |
| Noisy output                 | Pressure pulsation                     | Install snubber SNB-310.                       |

## 6. Overpressure
Pressure above 525 bar can permanently deform the diaphragm and shift the calibration. Any sensor exposed to more than 525 bar must be removed from service and calibrated before further use, even if the output looks normal.
