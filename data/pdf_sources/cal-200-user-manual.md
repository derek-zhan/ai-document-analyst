# CAL-200 Pressure Calibrator - User Manual
Document: OML-MAN-200 | Revision C | Issued 2026-04-01
Orbis Metrology Labs

## 1. Introduction
The CAL-200 is a portable pressure calibrator used as a reference standard for calibrating pressure sensors, gauges and transmitters in the field and in the laboratory. It measures pressure with an internal reference sensor and records results for export.

This manual applies to all CAL-200 units with firmware 3.0 or later. Read the safety section before first use.

## 2. Safety
- Never apply pressure above 110% of full scale (220 bar). The instrument shows error E-101 and the reading is invalid above this limit.
- Use only non-corrosive gases or hydraulic oil as the pressure medium.
- Vent all pressure before connecting or disconnecting hoses.
- Do not open the housing. There are no user-serviceable parts inside.
=== PAGE ===
## 3. Specifications

| Parameter               | Value                                   |
|-------------------------|-----------------------------------------|
| Pressure range          | 0 to 200 bar                            |
| Accuracy                | ±0.025% of full scale (±0.05 bar)       |
| Resolution              | 0.001 bar                               |
| Calibration interval    | 12 months                               |
| Warm-up time            | 30 minutes                              |
| Operating temperature   | 10 to 40 °C                             |
| Reference conditions    | 20 ± 2 °C, 30 to 70 % RH                |
| Pressure port           | 1/4" BSP female                         |
| Pressure media          | Non-corrosive gases, hydraulic oil      |
| Power                   | 4 × AA batteries, approx. 40 hours      |
| Data interface          | USB-C                                   |
| Weight                  | 1.2 kg                                  |

The accuracy specification applies at reference conditions after the full warm-up time. Outside 18 to 22 °C add ±0.002% of full scale per °C.
=== PAGE ===
## 4. Operation
### 4.1 Start-up
1. Press and hold POWER for 2 seconds.
2. Allow the instrument to warm up for 30 minutes before taking calibration readings. Readings taken earlier may drift by up to 0.02% of full scale.
3. With the port vented to atmosphere, press ZERO. The display shows "0.000 bar".

### 4.2 Taking readings
Connect the device under test and the CAL-200 to the same pressure source. Apply pressure, wait at least 30 seconds for the reading to stabilize, then press HOLD to record the point. Up to 2,000 points can be stored.

### 4.3 Leak test
Before every calibration, pressurize to full scale and hold for 2 minutes. If the pressure decays by more than 0.1 bar per minute, the instrument shows E-107. Find and fix the leak before continuing.

### 4.4 Exporting data
Connect USB-C and open Orbis Calibration Manager. Records export as CSV with timestamp, applied pressure and reading.
=== PAGE ===
## 5. Error codes

| Code  | Meaning                                       | Action                                                    |
|-------|-----------------------------------------------|-----------------------------------------------------------|
| E-101 | Overpressure (above 220 bar)                  | Vent immediately. Send for calibration check.             |
| E-102 | Zero drift above ±0.01% of full scale         | Vent the port and press ZERO.                             |
| E-103 | Low battery                                   | Replace all 4 batteries.                                  |
| E-104 | Reference sensor calibration expired          | Send the instrument for calibration. Do not use.          |
| E-105 | USB communication error                       | Reconnect the cable; restart Calibration Manager.         |
| E-106 | Temperature compensation fault                | Update firmware to 3.2.1 or later. See SB-2026-07.        |
| E-107 | Leak detected (decay above 0.1 bar/min)       | Check fittings and O-rings; repeat the leak test.         |
| E-108 | Internal memory full                          | Export and delete stored records.                         |

If an error persists after the listed action, contact Orbis service.
=== PAGE ===
## 6. Maintenance
- Inspect the port O-rings every 6 months. Replace with O-ring kit OK-200-KIT if damaged.
- Clean the pressure port with a lint-free cloth. Do not use solvents.
- Remove batteries if the instrument will be stored for more than 30 days.
- The CAL-200 must be calibrated every 12 months by an accredited laboratory. The instrument shows E-104 when the stored calibration date has expired.

## 7. Revision history

| Rev | Date       | Change                                                        |
|-----|------------|---------------------------------------------------------------|
| C   | 2026-04-01 | Warm-up time increased from 15 to 30 minutes. Added E-108.    |
| B   | 2025-01-15 | Added E-106 description.                                      |
| A   | 2024-03-10 | First issue.                                                  |
