#!/usr/bin/env python3
"""
oberon-ctl: Safe SMU undervolt & fan control utility for AMD 4700S (Oberon APU, SMU v70.18.0).

Mechanism
---------
On console-derived SMU v70.18.0, standard Curve Optimizer (0x55) and PPT/TDC/EDC
opcodes are stubbed/inert on the physical Vcore rail. The ONLY functional voltage
lever is RSMU command 0x0F (SetOverclockCpuVid) via SMN 0x03B10A20/A80/A88:

    V_target = 1.55 - (VID * 0.00625) V

WARNING / QUIRKS
----------------
- Static Rail Override: 0x0F locks VDDCR_CPU to a FIXED voltage across ALL active
  clocks (idle AND load). Idle cores still enter C6 sleep (~96 mV per-core),
  but active idle sits at ~1.21 V instead of dropping to ~0.90 V.
- Reboot Required to Restore Dynamic Scaling: Sending 0x0E (DisableOcMode) does
  NOT restore dynamic V/F scaling. Only a reboot/power-cycle restores stock scaling.
- Transient Burst Risk: Because voltage is flat across clocks, an aggressive VID
  may pass steady AVX2 stress tests yet crash/MCE during sudden 1T idle-to-4.0 GHz
  bursts. Start at 0x35 (1.219 V) before testing 0x38 (1.200 V).
"""
import argparse
import glob
import os
import struct
import subprocess
import sys
import time

DRV = "/sys/kernel/ryzen_smu_drv"
PCI_DEV = "00:00.0"
RSMU_CMD = 0x03B10A20
RSMU_RSP = 0x03B10A80
RSMU_ARG = 0x03B10A88

CMD_SET_OC_CPU_VID = 0x0F
CMD_GET_BOOST_LIMIT = 0x6E

SAFE_MIN_VOLTS = 1.100  # VID 0x48
SAFE_MAX_VOLTS = 1.350  # VID 0x20
STOCK_LOAD_VID = 0x23   # ~1.331 V (pinned load approximation only)


def vid_to_volts(vid: int) -> float:
    return 1.55 - (vid * 0.00625)


def volts_to_vid(volts: float) -> int:
    return max(0, min(0xFF, round((1.55 - volts) / 0.00625)))


def _setpci(*ops: str) -> subprocess.CompletedProcess:
    cmd = ["/usr/bin/setpci", "-s", PCI_DEV, *ops]
    if os.geteuid() != 0:
        cmd = ["sudo", "-n", *cmd]
    return subprocess.run(cmd, capture_output=True, text=True)


def _smn_read(addr: int, tries: int = 12) -> int:
    last = None
    for _ in range(tries):
        out = _setpci(f"B8.L={addr:X}", "BC.L").stdout.strip()
        if out and out.lower() != "ffffffff":
            val = int(out, 16)
            if val == last:
                return val
            last = val
        else:
            last = None
        time.sleep(0.004)
    return 0xFFFFFFFF


def _smn_write(addr: int, val: int, tries: int = 12) -> bool:
    masked = val & 0xFFFFFFFF
    for _ in range(tries):
        res = _setpci(f"B8.L={addr:X}", f"BC.L={masked:X}")
        if res.returncode == 0 and _smn_read(addr, 4) == masked:
            return True
        time.sleep(0.004)
    return False


def send_rsmu(cmd: int, arg0: int = 0) -> tuple[int, tuple[int, ...]]:
    """Send an RSMU command via ryzen_smu sysfs if present, else direct SMN via setpci."""
    if os.path.exists(f"{DRV}/rsmu_cmd"):
        with open(f"{DRV}/smu_args", "wb") as fa:
            fa.write(struct.pack("<6I", arg0, 0, 0, 0, 0, 0))
        with open(f"{DRV}/rsmu_cmd", "wb") as fc:
            fc.write(struct.pack("<I", cmd))
        with open(f"{DRV}/rsmu_cmd", "rb") as fc:
            status = struct.unpack("<I", fc.read(4))[0]
        with open(f"{DRV}/smu_args", "rb") as fa:
            out_args = struct.unpack("<6I", fa.read(24))
        return status, out_args

    # Direct SMN path via setpci.
    # CRITICAL: Never re-write RSMU_CMD during cleanup; latching CMD re-executes it.
    if not _smn_write(RSMU_RSP, 0):
        sys.exit("Error: SMN write failed. Run as root or configure passwordless sudo for /usr/bin/setpci.")
    for i in range(6):
        _smn_write(RSMU_ARG + (4 * i), arg0 if i == 0 else 0)
    _smn_write(RSMU_CMD, cmd)

    rsp = 0
    for _ in range(500):
        rsp = _smn_read(RSMU_RSP)
        if rsp != 0:
            break
        time.sleep(0.002)
    out = tuple(_smn_read(RSMU_ARG + (4 * i)) for i in range(6))
    return rsp, out


def find_hwmon(prefix: str) -> str | None:
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(f"{h}/name") as f:
                if f.read().strip().startswith(prefix):
                    return h
        except OSError:
            continue
    return None


def read_sensors() -> dict[str, int | None]:
    it87 = find_hwmon("it87")
    k10 = find_hwmon("k10temp")
    data: dict[str, int | None] = {"vcore_mv": None, "vddq_mv": None, "tctl_mc": None}
    if it87:
        for key, node in (("vcore_mv", "in0_input"), ("vddq_mv", "in1_input")):
            try:
                data[key] = int(open(f"{it87}/{node}").read().strip())
            except OSError:
                pass
    if k10:
        try:
            data["tctl_mc"] = int(open(f"{k10}/temp1_input").read().strip())
        except OSError:
            pass
    return data


def print_telemetry():
    s = read_sensors()
    vc = f"{s['vcore_mv']} mV" if s["vcore_mv"] is not None else "N/A (load it87)"
    vq = f"{s['vddq_mv']} mV" if s["vddq_mv"] is not None else "N/A"
    tc = f"{s['tctl_mc'] / 1000:.1f} °C" if s["tctl_mc"] is not None else "N/A"
    print(f"Telemetry -> VDDCR_CPU (in0): {vc} | VDDQ/SoC (in1): {vq} | Tctl: {tc}")


def apply_vid(vid: int, force: bool = False):
    volts = vid_to_volts(vid)
    if not force and not (SAFE_MIN_VOLTS <= volts <= SAFE_MAX_VOLTS):
        sys.exit(
            f"Refusing VID 0x{vid:02X} ({volts:.4f} V): outside safe range "
            f"[{SAFE_MIN_VOLTS:.3f} V .. {SAFE_MAX_VOLTS:.3f} V]. Pass --force to override."
        )
    st, _ = send_rsmu(CMD_SET_OC_CPU_VID, vid)
    time.sleep(0.5)
    print(f"SetOverclockCpuVid (0x0F): VID=0x{vid:02X} -> target {volts:.4f} V (rsp=0x{st:02X})")
    print_telemetry()
    print("NOTE: Rail is now FIXED across all active clocks until reboot/power-off.")


def set_fan(mode: str):
    it87 = find_hwmon("it87")
    if not it87:
        sys.exit("Error: it87 hwmon not found. Run: sudo modprobe it87 force_id=0x8772")
    if mode == "max":
        open(f"{it87}/pwm2_enable", "w").write("1\n")
        open(f"{it87}/pwm2", "w").write("255\n")
        print("Fan locked to 100% (pwm2=255).")
    else:
        open(f"{it87}/pwm2_enable", "w").write("2\n")
        print("Fan restored to automatic curve (pwm2_enable=2).")


def status():
    st, out = send_rsmu(CMD_GET_BOOST_LIMIT, 0)
    print(f"GetBoostLimit (0x6E) -> status=0x{st:02X}, fused_limit=0x{out[0]:X} (4000 MHz)")
    print_telemetry()


def main():
    p = argparse.ArgumentParser(description="AMD 4700S (Oberon) Undervolt & Fan Control")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Query boost limit and live Vcore/Tctl telemetry")

    p_uv = sub.add_parser("undervolt", help="Apply static CPU VID override (RSMU 0x0F)")
    grp = p_uv.add_mutually_exclusive_group(required=True)
    grp.add_argument("--vid", type=lambda x: int(x, 0), help="Hex/int VID (e.g. 0x38 = 1.200 V, 0x35 = 1.219 V)")
    grp.add_argument("--volts", type=float, help="Target voltage in Volts (e.g. 1.20)")
    p_uv.add_argument("--force", action="store_true", help="Bypass 1.100 V - 1.350 V safety clamp")

    sub.add_parser("stock-volts", help="Set VID 0x23 (~1.331 V pinned load voltage; reboot for true dynamic stock)")

    p_fan = sub.add_parser("fan", help="Set IT8772 CPU fan mode")
    p_fan.add_argument("mode", choices=["max", "auto"])

    args = p.parse_args()
    if args.cmd == "status":
        status()
    elif args.cmd == "undervolt":
        vid = args.vid if args.vid is not None else volts_to_vid(args.volts)
        apply_vid(vid, force=args.force)
    elif args.cmd == "stock-volts":
        apply_vid(STOCK_LOAD_VID, force=True)
    elif args.cmd == "fan":
        set_fan(args.mode)


if __name__ == "__main__":
    main()
