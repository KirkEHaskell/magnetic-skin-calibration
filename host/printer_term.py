"""Talk to the Ender-3 V3 SE over USB: a tiny G-code terminal.

Connect the printer's USB port to the laptop, power the printer on, then:
    python printer_term.py            # finds the port by itself
    python printer_term.py COM5       # or name it

On connect it sends M115 (firmware info) and M114 (position); neither moves anything.
Then type G-code lines and press Enter; the printer's replies print below. 'quit' exits.
Useful first commands:
    G28          home all axes (it WILL move: clear the bed first)
    G1 Z20 F600  move Z to 20 mm
    M114         where am I
    M400         wait until all moves finish (replies ok when done)
    M18          motors off
"""
import sys
import threading
import time

import serial
import serial.tools.list_ports

BAUD = 115200
CH340_VID = 0x1A86  # USB-serial chip on Creality boards


def find_port() -> str:
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if p.vid == CH340_VID:
            return p.device
    print("No printer found. Ports seen:")
    for p in ports:
        print(f"  {p.device}  {p.description}")
    if not ports:
        print("  (none) - is the USB cable in and the printer switched on?")
    sys.exit(1)


def reader(ser: serial.Serial) -> None:
    while ser.is_open:
        try:
            line = ser.readline().decode(errors="replace").rstrip()
        except serial.SerialException:
            break
        if line:
            print(f"  < {line}")


def main() -> None:
    port = sys.argv[1] if len(sys.argv) > 1 else find_port()
    print(f"opening {port} at {BAUD}...")
    ser = serial.Serial(port, BAUD, timeout=0.2)
    time.sleep(2)  # the board may reboot when the port opens; let it finish
    threading.Thread(target=reader, args=(ser,), daemon=True).start()

    for cmd in ("M115", "M114"):
        ser.write((cmd + "\n").encode())
        time.sleep(0.5)

    try:
        while True:
            cmd = input().strip()
            if cmd.lower() in ("quit", "exit"):
                break
            if cmd:
                ser.write((cmd + "\n").encode())
    except (KeyboardInterrupt, EOFError):
        pass
    ser.close()


if __name__ == "__main__":
    main()
