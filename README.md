# oberon-smu-tools

Hardware-validated Linux undervolting, telemetry, and IT8772 fan control tools for the **AMD 4700S Desktop Kit** (Zen 2 Oberon / Ariel APU, `CPUID family 0x17, model 0x47`, PCI Root Complex `1022:13e0`, `SMU v70.18.0`).

---

## Breakthrough: True Software Undervolting via `SetOverclockCpuVid` (`0x0F`)

Earlier assumptions that `SetAllCoreCurveOptimizer` (`0x55`) adjusted voltage on `SMU v70.18.0` were disproven by direct Super I/O (`it8772 in0`) rail measurements: **Curve Optimizer (`0x55`) and PPT/TDC/EDC (`0x53`/`0x54`/`0x56`) opcodes are stubbed/inert on this console firmware.**

The **only** functional voltage control on the AMD 4700S is **RSMU command `0x0F` (`SetOverclockCpuVid`)** sent to the RSMU mailbox at SMN `0x03B10A20` (CMD), `0x03B10A80` (RSP), and `0x03B10A88` (ARG0):

$$V_{\text{target}} = 1.55\text{ V} - (\text{VID} \times 0.00625\text{ V})$$

### Validated Silicon Results (`it8772 in0` = Real `VDDCR_CPU`, AVX2/FMA Load)
| Setting | VID (Hex / Dec) | Target Voltage | Real Load `in0` | All-Core Sustained Clock | Max `Tctl` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **True Stock (Boot)** | Dynamic | Dynamic | `1272–1356 mV` | `3.51–3.75 GHz` | `95.8 °C` | Thermal/power throttles under 8T AVX2 |
| **Conservative UV** | `0x35` (`53`) | `1.219 V` | `1236 mV` | **4.00 GHz** | `90.4 °C` | Recommended safe starting point |
| **Sweet-Spot UV** | `0x38` (`56`) | `1.200 V` | `1224 mV` | **4.00 GHz** | `84–94 °C` | Validated 1T/4T/8T, 0 MCEs, eliminates throttling |
| **Golden UV** | `0x3C` (`60`) | `1.175 V` | `1188 mV` | **4.00 GHz** | `92.0 °C` | Validated PassMark 19,586 (+9.4% vs avg), closed panel, 0 MCEs |
| **Golden UV** | `0x3C` (`60`) | `1.175 V` | `1188 mV` | **4.00 GHz** | `92.0 °C` | Validated PassMark 19,586 (+9.4% vs avg), closed panel, 0 MCEs |

---

## Dangers, Quirks & Mandatory Safeguards

1. **Static Rail Mode (No Dynamic Voltage Scaling):**
   - Command `0x0F` switches `VDDCR_CPU` from dynamic Precision Boost VID scaling into a **fixed voltage rail** across all active clocks (`~1212 mV` idle / `~1224 mV` load at `0x38`).
   - Idle cores still enter `C6` deep power-gating (`~96 mV` at the core), so idle package power remains low, but active idle sits at `~1.21 V` instead of dropping to `~0.90 V`.
2. **One-Way Until Reboot (`0x0E` Does Not Restore Stock):**
   - Sending `DisableOcMode` (`0x0E`) does **not** restore dynamic voltage scaling on `v70.18.0`.
   - **Fix:** Only a full **reboot or power cycle** resets the SMU back to stock dynamic voltage scaling. Running `oberon-ctl.py stock-volts` (`0x23` / `1.331 V`) only approximates stock load voltage while keeping the rail pinned.
3. **Light-Load / Single-Core Burst Instability Risk:**
   - Because voltage is flat across all clocks, an overly aggressive VID (below `0x38` / `1.200 V`) can pass heavy multi-core AVX2 loads yet crash or log Machine Check Exceptions (`MCE`) during sudden single-core idle-to-4.0 GHz desktop bursts.
   - **Fix:** Validate with `sudo dmesg -T | grep -iE "mce|hardware error"` after light desktop usage and gaming. If any MCE appears, step back to `--vid 0x35` (`1.219 V`).
4. **SMU Mailbox Re-Latch Bug (For Developers):**
   - Never rewrite `RSMU_CMD` (`0x03B10A20`) during script cleanup or signal handling—writing `CMD` latches and re-executes whatever command was written, silently overwriting the active VID.
5. **Never Brute-Force RSMU Opcodes:**
   - Undocumented opcodes in the `0x05..0x10` range (outside `0x0F`) can trigger immediate SMU clock-gating freezes requiring a hard power cycle.
6. **Kernel Config-Space Warning:**
   - Using the `setpci` backend emits a benign kernel log line (`setpci: Unexpected write to kernel-exclusive config offset b8`). This is normal for userspace SMN access.

---

## Usage

```bash
# Load IT8772 sensor/fan driver (if not loaded at boot)
sudo modprobe it87 force_id=0x8772

# Check live VDDCR_CPU (in0), VDDQ (in1), and Tctl
./oberon-ctl.py status

# Apply validated 1.200 V (VID 0x38) undervolt for locked 4.00 GHz all-core boost
./oberon-ctl.py undervolt --vid 0x38
# Or conservative 1.219 V (VID 0x35):
./oberon-ctl.py undervolt --vid 0x35

# Lock CPU fan to 100% or restore automatic curve
sudo ./oberon-ctl.py fan max
sudo ./oberon-ctl.py fan auto

```
