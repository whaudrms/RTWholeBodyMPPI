#!/usr/bin/env bash
# Terminal setup for the Go2 MPPI runtime (bash; source it). The counterpart of go2_ws prepare_real.bash, without ROS.
#
#   source setup_go2.bash [interface=enp52s0] [PC_IP/CIDR=192.168.123.99/24] [robot_IP=192.168.123.161]
#       network + environment + release of the official controller (asks first: the robot drops)
#   source setup_go2.bash --network-only [interface] [PC_IP/CIDR] [robot_IP]
#       network + environment; the official controller keeps running
#   source setup_go2.bash --env-only
#       environment only: additional terminals, the unitree_mujoco simulator
#
# Environment: conda env $GO2_MPPI_CONDA_ENV (default wb-mppi); /opt/ros entries are removed from
# PYTHONPATH (ROS Humble adds Python 3.10 packages); CYCLONEDDS_URI is unset (unitree_sdk2py
# passes its own DDS settings for --interface).

_go2_mppi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

_go2_mppi_environment() {
  local env_name="${GO2_MPPI_CONDA_ENV:-wb-mppi}" conda_base
  if ! declare -F conda >/dev/null; then
    conda_base="$(dirname -- "$(dirname -- "${CONDA_EXE:-$HOME/miniforge3/bin/conda}")")"
    if [[ ! -f "$conda_base/etc/profile.d/conda.sh" ]]; then
      echo "conda not found in $conda_base; set CONDA_EXE" >&2
      return 1
    fi
    source "$conda_base/etc/profile.d/conda.sh" || return 1
  fi
  if [[ "${CONDA_DEFAULT_ENV:-}" != "$env_name" ]]; then
    conda activate "$env_name" || return 1
  fi
  PYTHONPATH="$(tr ':' '\n' <<<"${PYTHONPATH:-}" | grep -v -e '^/opt/ros/' -e '^$' | paste -sd: -)"
  if [[ -n "$PYTHONPATH" ]]; then export PYTHONPATH; else unset PYTHONPATH; fi
  unset CYCLONEDDS_URI
  if ! python -c 'import mujoco, unitree_sdk2py' 2>/dev/null; then
    echo "mujoco or unitree_sdk2py cannot be imported in conda env $env_name." >&2
    echo "Install steps: $_go2_mppi_root/whole_body_mppi/hardware/README.md (Install)" >&2
    return 1
  fi
  echo "Go2 MPPI environment: conda env $env_name ($(python --version 2>&1)), scripts in $_go2_mppi_root/scripts"
}

_go2_mppi_network() {
  local interface="$1" address="$2" robot_ip="$3"
  local profile="go2-real-${interface}" command_name
  for command_name in nmcli ip sudo ping; do
    command -v "$command_name" >/dev/null || { echo "Missing command: $command_name" >&2; return 1; }
  done
  if [[ "$(nmcli -g GENERAL.TYPE device show "$interface" 2>/dev/null)" != ethernet ]]; then
    echo "Expected an Ethernet interface: $interface" >&2
    return 1
  fi
  if [[ ! "$address" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/[0-9]+$ ]]; then
    echo "Invalid PC IPv4/CIDR: $address" >&2
    return 1
  fi
  # Same NetworkManager profile as go2_ws prepare_real.bash: both stacks reuse one manual IPv4 setting.
  echo "Preparing $interface: PC=$address, robot=$robot_ip, profile=$profile (the connection is reactivated)"
  sudo -v || return 1
  if ! nmcli -g connection.id connection show "$profile" >/dev/null 2>&1; then
    sudo nmcli connection add type ethernet ifname "$interface" con-name "$profile" \
      connection.autoconnect no ipv4.method manual ipv4.addresses "$address" \
      ipv4.never-default yes ipv6.method disabled || return 1
  fi
  sudo nmcli connection modify "$profile" connection.interface-name "$interface" \
    connection.autoconnect no ipv4.method manual ipv4.addresses "$address" \
    ipv4.gateway '' ipv4.dns '' ipv4.routes '' ipv4.never-default yes ipv6.method disabled || return 1
  sudo nmcli connection up "$profile" ifname "$interface" || return 1
  ip -4 -br addr show dev "$interface"
  if ping -I "$interface" -c 2 -W 1 "$robot_ip" >/dev/null; then
    echo "Robot IP responds: $robot_ip"
  else
    echo "Warning: no ping response from $robot_ip (power, cable, robot IP?). Ping alone does not prove DDS." >&2
  fi
}

_go2_mppi_setup() {
  local mode=release
  case "${1:-}" in
    -h|--help)
      sed -n '2,13p' "${BASH_SOURCE[0]}"
      return 0 ;;
    --env-only)
      if (( $# != 1 )); then
        echo '--env-only takes no other arguments' >&2
        return 1
      fi
      _go2_mppi_environment
      return $? ;;
    --network-only)
      mode=network
      shift ;;
    -*)
      echo "Unknown option: $1 (see --help)" >&2
      return 1 ;;
  esac
  if (( $# > 3 )); then
    echo 'Expected at most: interface PC_IP/CIDR robot_IP (see --help)' >&2
    return 1
  fi
  local interface="${1:-enp52s0}" address="${2:-192.168.123.99/24}" robot_ip="${3:-192.168.123.161}"
  local mode_check="$_go2_mppi_root/scripts/go2_mode_check.py" run answer
  _go2_mppi_network "$interface" "$address" "$robot_ip" || return 1
  _go2_mppi_environment || return 1
  printf -v run 'python %q --interface %q --task stand_hw' "$_go2_mppi_root/scripts/run_mppi_go2.py" "$interface"

  if [[ "$mode" == network ]]; then
    python "$mode_check" "$interface"  # read-only
    echo 'Network ready. The official controller was NOT released.'
    echo "Run with the release (support the body first): $run --release-official-mode"
    return 0
  fi
  echo 'Next: release the official controller. The robot drops when it is released: support the body.'
  read -r -p 'Body supported, release now? [y/N] ' answer || answer=
  if [[ "$answer" != [yY] ]]; then
    echo 'Not released. Network and environment are ready; release later with:'
    printf '  python %q %q --release\n' "$mode_check" "$interface"
    return 1
  fi
  if ! python "$mode_check" "$interface" --release; then
    echo 'The release could not be verified. Do not start run_mppi_go2.py.' >&2
    return 1
  fi
  echo 'Ready. Robot control has not been started. Next:'
  echo "  $run"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'Source this file so the environment stays in your terminal:' >&2
  printf '  source %q --help\n' "$0" >&2
  exit 1
fi
_go2_mppi_setup "$@"
_go2_mppi_status=$?
unset -f _go2_mppi_setup _go2_mppi_network _go2_mppi_environment
unset _go2_mppi_root
# Expanded now, so the status variable can be removed before returning it.
eval "unset _go2_mppi_status; return $_go2_mppi_status"
