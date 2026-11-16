"""Read Feetech STS position registers only; no torque or motion commands.

Positions are encoder units; delta degrees use 4096 counts per revolution.
No joint zero calibration or UR5e direction mapping is applied.
"""
import argparse
import fcntl
import os
import select
import termios
import time
import socket
import json
import uuid


def read_position(fd, servo_id):
    # STS READ instruction, address 56 (present position), length 2.
    body = bytes([servo_id, 4, 2, 56, 2])
    packet = b'\xff\xff' + body + bytes([(~sum(body)) & 255])
    termios.tcflush(fd, termios.TCIFLUSH)
    if os.write(fd, packet) != len(packet):
        raise OSError('Incomplete read request')
    data = bytearray()
    deadline = time.monotonic() + 0.1
    while time.monotonic() < deadline:
        if not select.select([fd], [], [], max(0, deadline-time.monotonic()))[0]:
            break
        data.extend(os.read(fd, 256))
        while len(data) >= 4:
            if data[:2] != b'\xff\xff':
                del data[0]
                continue
            size = data[3] + 4
            if size < 6 or size > 64:
                del data[0]
                continue
            if len(data) < size:
                break
            reply = bytes(data[:size])
            del data[:size]
            if reply == packet:  # Ignore a possible adapter echo.
                continue
            if reply[2] != servo_id or sum(reply[2:]) & 255 != 255:
                continue
            if reply[4]:
                raise ValueError(f'servo error 0x{reply[4]:02x}')
            if reply[3] != 4:
                raise ValueError('Unexpected position response length')
            value = reply[5] | reply[6] << 8
            return -(value & 0x7fff) if value & 0x8000 else value
    raise TimeoutError('no valid reply')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7044528-if00')
    parser.add_argument('--seconds', type=float, default=0, help='0: run until Ctrl+C')
    parser.add_argument('--udp', action='store_true', help='Send complete six-axis delta_deg to localhost:5005')
    args = parser.parse_args()
    session, seq = uuid.uuid4().hex, 0
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.udp else None
    fd = os.open(args.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    saved = None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.ioctl(fd, termios.TIOCEXCL)
        saved = termios.tcgetattr(fd)
        settings = termios.tcgetattr(fd)
        settings[:4] = [0, 0, termios.CS8 | termios.CLOCAL | termios.CREAD, 0]
        settings[4:6] = [termios.B1000000, termios.B1000000]
        settings[6][termios.VMIN] = 0
        settings[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, settings)
        print('READ ONLY, 1 Mbps, IDs 1–6. No torque/goal writes. Ctrl+C stops.', flush=True)
        print('Move U-Arm by hand if already freely movable; delta is relative to first reading.', flush=True)
        origins, lows, highs = {}, {}, {}
        start = time.monotonic()
        while not args.seconds or time.monotonic()-start < args.seconds:
            cycle_start = time.monotonic()
            row = []
            deltas = []
            for servo_id in range(1, 7):
                try:
                    pos = read_position(fd, servo_id)
                    origins.setdefault(servo_id, pos)
                    lows[servo_id] = min(lows.get(servo_id, pos), pos)
                    highs[servo_id] = max(highs.get(servo_id, pos), pos)
                    delta = ((pos-origins[servo_id]+2048) % 4096-2048)*360/4096
                    deltas.append(delta)
                    row.append(f'ID{servo_id}={pos:5d} ({delta:+7.2f} deg)')
                except (TimeoutError, ValueError) as exc:
                    row.append(f'ID{servo_id}: {exc}')
            if not args.udp or seq % 30 == 0 or len(deltas) != 6:
                print(' | '.join(row), flush=True)
            if udp is not None and len(deltas) == 6:
                udp.sendto(json.dumps({'delta_deg': deltas, 'session': session, 'seq': seq,
                                      'sent_monotonic': cycle_start}).encode(), ('127.0.0.1', 5005))
            seq += 1
            time.sleep(max(0, (1/60 if args.udp else 0.2)-(time.monotonic()-cycle_start)))
        print('Encoder ranges:', {i: [lows[i], highs[i]] for i in lows}, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if saved is not None:
            termios.tcsetattr(fd, termios.TCSANOW, saved)
        os.close(fd)
        if udp is not None:
            udp.close()


if __name__ == '__main__':
    main()
