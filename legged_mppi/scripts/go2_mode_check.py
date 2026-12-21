"""Query (and optionally release) the official Go2 locomotion controller over unitree_sdk2 DDS.

    python scripts/go2_mode_check.py enp52s0            # read-only
    python scripts/go2_mode_check.py enp52s0 --release  # support the body first!

Exit codes: 0 released (or query ok), 2 query failed, 3 still active. Sends no motor commands.
"""
import argparse
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whole_body_mppi.hardware import unitree_io  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('interface', help='Ethernet interface to the robot, e.g. enp52s0')
    parser.add_argument('--release', action='store_true', help='release the official controller and verify')
    args = parser.parse_args()
    if args.interface == 'lo' or args.interface not in {name for _, name in socket.if_nameindex()}:
        print('Interface unavailable or loopback; no query sent.', file=sys.stderr)
        return 2
    unitree_io.initialize_dds(0, args.interface)
    try:
        mode = unitree_io.official_mode(release=args.release)
    except RuntimeError as error:
        print(f'UNKNOWN or ACTIVE: {error}', file=sys.stderr)
        return 3 if 'still active' in str(error) else 2
    if mode:
        print(f'ACTIVE: official mode "{mode}" is selected.')
        return 3 if args.release else 0
    print('RELEASED: no official locomotion mode is active.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
