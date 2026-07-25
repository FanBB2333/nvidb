from typing import Literal, Optional
from blessed import Terminal
import logging
import sys
import os
import subprocess
import getpass
import json
import socket
import textwrap
import time
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from collections import deque
from io import StringIO
import threading

import pynvml
import paramiko
from paramiko import AuthenticationException
from paramiko.client import SSHClient, AutoAddPolicy
from paramiko.ssh_exception import NoValidConnectionsError, PasswordRequiredException
import pandas as pd
from termcolor import colored, cprint
from . import config as nvidb_config
from .data_modules import ServerInfo, ServerListInfo
from .dcgm import make_dcgm_snapshot_command
from .metrics import ADVANCED_METRIC_GROUPS, present_columns
from .mouse import (
    DISABLE_SEQUENCE as MOUSE_DISABLE_SEQUENCE,
    ENABLE_SEQUENCE as MOUSE_ENABLE_SEQUENCE,
    MouseSequenceParser,
)
from .nvml import PynvmlCollector, make_nvml_agent_command
from .utils import xml_to_dict, num_from_str, units_from_str, extract_numbers, extract_value_and_unit, format_bandwidth, get_utilization_color, get_memory_color, get_memory_ratio_color


def parse_leading_float(value):
    """Return the first numeric component of a text field, or None."""
    if value is None:
        return None
    numbers = extract_numbers(str(value))
    if not numbers:
        return None
    try:
        return float(numbers[0])
    except (TypeError, ValueError):
        return None


def nvidbInit():
    pynvml.nvmlInit()
    gpu_count = pynvml.nvmlDeviceGetCount()
    for i in range(gpu_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        name = pynvml.nvmlDeviceGetName(handle)
        temperature = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        print("GPU", i, "Name:", name)
        print("GPU", i, "Temperature:", temperature, "C")


class BaseClient(ABC):
    """Base class for both RemoteClient and LocalClient with common functionality"""
    
    def __init__(self):
        self.host = None
        self.port = None
        self.username = None
        self.description = None
        self.connected = False
        self.last_connect_error = None
        self.last_error_type = None

    def _set_connect_error(self, message: str, error_type: str = "error"):
        self.connected = False
        self.last_connect_error = message
        self.last_error_type = error_type
    
    @abstractmethod
    def connect(self) -> bool:
        """Connect to the client (remote or local)"""
        pass
    
    @abstractmethod
    def execute_command(self, command: str) -> str:
        """Execute a command and return the output"""
        pass

    def query_nvml_snapshot(self) -> dict:
        """Query one NVML snapshot on the target using a short-lived helper."""
        output = self.execute_command(make_nvml_agent_command(once=True))
        if not isinstance(output, str):
            return {
                "ok": False,
                "backend": "ctypes",
                "error": "NVML helper returned no output",
            }
        for line in reversed(output.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
        return {
            "ok": False,
            "backend": "ctypes",
            "error": "NVML helper returned invalid JSON",
        }

    def _chunked(self, items, chunk_size: int):
        for i in range(0, len(items), chunk_size):
            yield items[i : i + chunk_size]

    @staticmethod
    def _unique_pids(pids):
        """Clean and de-duplicate PIDs (preserve order)."""
        seen = set()
        unique_pids = []
        for pid in pids or ():
            pid_str = str(pid).strip()
            if not pid_str or pid_str == "N/A":
                continue
            if pid_str in seen:
                continue
            seen.add(pid_str)
            unique_pids.append(pid_str)
        return unique_pids

    def get_pid_user_map(self, pids, chunk_size: int = 128):
        """Batch query pid -> username mapping via a single ps call (or a few chunked calls)."""
        unique_pids = self._unique_pids(pids)
        if not unique_pids:
            return {}

        pid_to_user = {}
        for pid_chunk in self._chunked(unique_pids, chunk_size):
            pid_list = ",".join(pid_chunk)
            output = self.execute_command(f"ps -o pid=,user= -p {pid_list}")
            if not isinstance(output, str) or not output.strip():
                continue
            for line in output.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                pid_str, username = parts[0].strip(), parts[1].strip()
                if pid_str and username:
                    pid_to_user[pid_str] = username

        return pid_to_user

    # `ps` keyword sets tried in order: Linux (with thread count), BSD/macOS,
    # then the minimal set every ps implementation supports. `args` stays last
    # because it is the only field that may contain spaces.
    PROCESS_DETAIL_FIELD_SETS = (
        ("pid", "user", "pcpu", "pmem", "rss", "etime", "stat", "nlwp", "args"),
        ("pid", "user", "pcpu", "pmem", "rss", "etime", "stat", "args"),
        ("pid", "user", "args"),
    )

    def _query_pid_details(self, pids, fields, chunk_size: int):
        selector = ",".join(f"{field}=" for field in fields)
        details = {}
        for pid_chunk in self._chunked(pids, chunk_size):
            pid_list = ",".join(pid_chunk)
            output = self.execute_command(f"ps -o {selector} -p {pid_list}")
            if not isinstance(output, str) or not output.strip():
                continue
            for line in output.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, len(fields) - 1)
                if len(parts) < len(fields):
                    continue
                values = dict(zip(fields, parts))
                pid_str = values.get("pid", "").strip()
                if not pid_str:
                    continue
                details[pid_str] = {
                    "username": values.get("user") or None,
                    "cpu_percent": parse_leading_float(values.get("pcpu")),
                    "mem_percent": parse_leading_float(values.get("pmem")),
                    "rss_kb": parse_leading_float(values.get("rss")),
                    "elapsed": (values.get("etime") or "").strip() or None,
                    "state": (values.get("stat") or "").strip() or None,
                    "threads": parse_leading_float(values.get("nlwp")),
                    "command": (values.get("args") or "").strip() or None,
                }
        return details

    def get_pid_process_info(self, pids, chunk_size: int = 128):
        """Batch query htop-style details (CPU, RSS, state, full command) per pid."""
        unique_pids = self._unique_pids(pids)
        if not unique_pids:
            return {}

        for fields in self.PROCESS_DETAIL_FIELD_SETS:
            details = self._query_pid_details(unique_pids, fields, chunk_size)
            if details:
                return details
        return {}

    def test(self):
        """Test connection with ls command"""
        try:
            result = self.execute_command('ls')
            logging.info(msg=f"Test result: {result}")
            return result
        except Exception as e:
            logging.error(msg=f"Test command failed: {e}")
            return ""
    
    def get_os_info(self) -> str:
        """Get operating system information"""
        try:
            result = self.execute_command('uname -a')
            return result
        except Exception as e:
            logging.error(msg=f"Failed to get OS info: {e}")
            return ""
    
    def get_gpu_stats(self, command='nvidia-smi --query-gpu=timestamp,name,pci.bus_id,driver_version,pstate,pcie.link.gen.max,pcie.link.gen.current,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.free,memory.used --format=csv') -> pd.DataFrame:
        """Get GPU statistics in CSV format"""
        try:
            result = self.execute_command(command)
            stats = pd.read_csv(StringIO(result), header=0)
            return stats
        except Exception as e:
            logging.error(msg=f"Failed to get GPU stats: {e}")
            return pd.DataFrame()
    
    def get_full_gpu_info(self):
        """Get GPU information (base + optional advanced profiling).

        - Base table: NVML, with `nvidia-smi -q -x` used only when NVML is unavailable.
        - Advanced table (DCGM profiling): fetched via DCGM python bindings when available.
        """
        if getattr(self, "connected", True) is False:
            error_message = getattr(self, "last_connect_error", None) or "Not connected"
            error_type = getattr(self, "last_error_type", None) or "error"
            return pd.DataFrame(), {"error": error_message, "error_type": error_type}

        def safe_get_text(element, path, default="N/A"):
            """Safely get text from XML element, return default if not found."""
            if element is None:
                return default
            found = element.find(path)
            return found.text if found is not None else default

        def _format_percent(value):
            try:
                return f"{int(round(float(value)))} %"
            except (TypeError, ValueError):
                return "N/A"

        def _format_mib(value):
            try:
                return f"{int(round(float(value) / (1024 * 1024)))} MiB"
            except (TypeError, ValueError):
                return "N/A"

        def _format_kib_per_second(value):
            try:
                return f"{int(round(float(value)))} KB/s"
            except (TypeError, ValueError):
                return "N/A"

        def _format_watts(value):
            try:
                watts = float(value) / 1000.0
            except (TypeError, ValueError):
                return "N/A"
            return f"{watts:.2f} W"

        def _format_temperature(value):
            try:
                return f"{int(round(float(value)))} C"
            except (TypeError, ValueError):
                return "N/A"

        def _fetch_nvml_base():
            try:
                payload = self.query_nvml_snapshot()
            except Exception as error:
                logging.debug(msg=f"Failed to query NVML snapshot: {error}")
                return (
                    pd.DataFrame(),
                    {
                        "data_source": "nvml",
                        "nvml_error": f"{type(error).__name__}: {error}",
                    },
                    False,
                )

            if not isinstance(payload, dict) or payload.get("ok") is not True:
                error = (
                    payload.get("error", "NVML snapshot failed")
                    if isinstance(payload, dict)
                    else "NVML helper returned an invalid payload"
                )
                return (
                    pd.DataFrame(),
                    {"data_source": "nvml", "nvml_error": str(error)},
                    False,
                )

            gpus = payload.get("gpus")
            if not isinstance(gpus, list):
                return (
                    pd.DataFrame(),
                    {
                        "data_source": "nvml",
                        "nvml_error": "NVML snapshot did not contain a GPU list",
                    },
                    False,
                )

            rows = []
            for fallback_index, gpu in enumerate(gpus):
                if not isinstance(gpu, dict):
                    continue
                try:
                    gpu_index = int(gpu.get("gpu_index", fallback_index))
                except (TypeError, ValueError):
                    gpu_index = fallback_index

                processes = []
                for process in gpu.get("processes") or []:
                    if not isinstance(process, dict):
                        continue
                    used_memory = _format_mib(process.get("used_gpu_memory_bytes"))
                    processes.append(
                        {
                            "gpu_instance_id": process.get("gpu_instance_id"),
                            "compute_instance_id": process.get("compute_instance_id"),
                            "pid": process.get("pid"),
                            "type": process.get("type") or "N/A",
                            "process_name": process.get("process_name") or "N/A",
                            "used_memory": used_memory,
                            "username": process.get("username"),
                        }
                    )

                performance_state = gpu.get("performance_state")
                try:
                    power_state = f"P{int(performance_state)}"
                except (TypeError, ValueError):
                    power_state = "N/A"

                rows.append(
                    {
                        "gpu_index": gpu_index,
                        "product_name": gpu.get("name") or "Unknown GPU",
                        "product_architecture": gpu.get("architecture") or "N/A",
                        "tx_util": _format_kib_per_second(gpu.get("pcie_tx_kib_per_s")),
                        "rx_util": _format_kib_per_second(gpu.get("pcie_rx_kib_per_s")),
                        "fan_speed": _format_percent(gpu.get("fan_percent")),
                        "total": _format_mib(gpu.get("memory_total_bytes")),
                        "used": _format_mib(gpu.get("memory_used_bytes")),
                        "free": _format_mib(gpu.get("memory_free_bytes")),
                        "gpu_util": _format_percent(gpu.get("gpu_util_percent")),
                        "memory_util": _format_percent(gpu.get("memory_util_percent")),
                        "gpu_temp": _format_temperature(gpu.get("temperature_c")),
                        "power_state": power_state,
                        "power_draw": _format_watts(gpu.get("power_usage_mw")),
                        "current_power_limit": _format_watts(gpu.get("power_limit_mw")),
                        "processes": processes,
                    }
                )

            backend = payload.get("backend") or "unknown"
            detail = "nvidia-ml-py" if backend == "pynvml" else "libnvidia-ml.so.1"
            system_info = {
                "driver_version": payload.get("driver_version") or "N/A",
                "cuda_version": payload.get("cuda_version") or "N/A",
                "attached_gpus": str(len(rows)),
                "data_source": "nvml",
                "data_source_detail": detail,
                "nvml_backend": backend,
            }
            return pd.DataFrame(rows), system_info, True

        def _fetch_nvidia_smi_base():
            try:
                result = self.execute_command("nvidia-smi -q -x")
                if not result or not result.strip() or not result.strip().startswith("<?xml"):
                    return pd.DataFrame(), {"data_source": "unsupported", "unsupported": True}

                root = ET.fromstring(result)
                driver_version = safe_get_text(root, "driver_version", "N/A")
                cuda_version = safe_get_text(root, "cuda_version", "N/A")
                attached_gpus = safe_get_text(root, "attached_gpus", "0")
                gpus = root.findall("gpu")
                rows = []

                for gpu_index, gpu in enumerate(gpus):
                    product_name = safe_get_text(gpu, "product_name", "Unknown GPU")
                    product_architecture = safe_get_text(gpu, "product_architecture", "N/A")

                    pci = gpu.find("pci")
                    tx_util = safe_get_text(pci, "tx_util", "N/A")
                    rx_util = safe_get_text(pci, "rx_util", "N/A")
                    fan_speed = safe_get_text(gpu, "fan_speed", "N/A")

                    fb_memory_usage = gpu.find("fb_memory_usage")
                    total = safe_get_text(fb_memory_usage, "total", "N/A")
                    used = safe_get_text(fb_memory_usage, "used", "N/A")
                    free = safe_get_text(fb_memory_usage, "free", "N/A")

                    utilization = gpu.find("utilization")
                    gpu_util = safe_get_text(utilization, "gpu_util", "N/A")
                    memory_util = safe_get_text(utilization, "memory_util", "N/A")

                    temperature = gpu.find("temperature")
                    gpu_temp = safe_get_text(temperature, "gpu_temp", "N/A")

                    gpu_power_readings = gpu.find("gpu_power_readings")
                    # On newer drivers (e.g. WSL/591.x) the P-state under
                    # <gpu_power_readings><power_state> is deprecated and returns
                    # "Requested functionality has been deprecated"; the real perf
                    # state now lives in <gpu><performance_state>.
                    power_state = safe_get_text(gpu_power_readings, "power_state", "N/A")
                    if not power_state or power_state == "N/A" or "deprecated" in power_state.lower():
                        power_state = safe_get_text(gpu, "performance_state", "N/A")

                    power_draw = safe_get_text(gpu_power_readings, "power_draw", None)
                    if power_draw is None or power_draw == "N/A":
                        power_draw = safe_get_text(gpu_power_readings, "instant_power_draw", "N/A")

                    current_power_limit = safe_get_text(gpu_power_readings, "current_power_limit", "N/A")

                    processes = gpu.find("processes")

                    rows.append(
                        {
                            "gpu_index": gpu_index,
                            "product_name": product_name,
                            "product_architecture": product_architecture,
                            "tx_util": tx_util,
                            "rx_util": rx_util,
                            "fan_speed": fan_speed,
                            "total": total,
                            "used": used,
                            "free": free,
                            "gpu_util": gpu_util,
                            "memory_util": memory_util,
                            "gpu_temp": gpu_temp,
                            "power_state": power_state,
                            "power_draw": power_draw,
                            "current_power_limit": current_power_limit,
                            "processes": processes,
                        }
                    )

                stats = pd.DataFrame(rows)
                system_info = {
                    "driver_version": driver_version,
                    "cuda_version": cuda_version,
                    "attached_gpus": attached_gpus,
                    "data_source": "nvidia-smi",
                    "data_source_detail": "nvidia-smi -q -x",
                }
                return stats, system_info

            except Exception as e:
                logging.debug(msg=f"Failed to get base GPU info via nvidia-smi: {e}")
                return pd.DataFrame(), {"data_source": "unsupported", "unsupported": True}

        stats, system_info, nvml_ok = _fetch_nvml_base()
        if not nvml_ok:
            nvml_error = system_info.get("nvml_error", "NVML unavailable")
            stats, system_info = _fetch_nvidia_smi_base()
            system_info["fallback_reason"] = nvml_error
            if system_info.get("data_source") == "unsupported":
                system_info["nvml_error"] = nvml_error
        if stats.empty:
            return stats, system_info

        def fmt_percent(value) -> str:
            if value is None:
                return "N/A"
            text = str(value).strip()
            if not text or text in {"N/A", "-"}:
                return "N/A"
            try:
                num = float(text)
            except Exception:
                # Already formatted?
                return text
            # Profiling fields may be 0-1 ratios; normalize to 0-100%.
            if 0.0 <= num <= 1.0:
                num *= 100.0
            if num < 0:
                num = 0.0
            if num > 100:
                num = 100.0
            return f"{num:.0f}%"

        def fmt_temp_c(value) -> str:
            if value is None:
                return "N/A"
            try:
                num = float(value)
            except Exception:
                return "N/A"
            return f"{num:.0f} C"

        def fmt_watts(value) -> str:
            if value is None:
                return "N/A"
            try:
                num = float(value)
            except Exception:
                return "N/A"
            return f"{num:.1f} W" if abs(num - int(num)) > 0.01 else f"{int(num)} W"

        # Fetch advanced profiling metrics via DCGM (optional)
        try:
            dcgm_cmd = make_dcgm_snapshot_command()
            dcgm_out = self.execute_command(dcgm_cmd)
            payload = None
            if isinstance(dcgm_out, str) and dcgm_out.strip():
                for line in reversed(dcgm_out.splitlines()):
                    line = line.strip()
                    if not line or not line.startswith("{"):
                        continue
                    try:
                        payload = json.loads(line)
                        break
                    except Exception:
                        continue

            if isinstance(payload, dict) and payload.get("ok") is True:
                gpus = payload.get("gpus") or []
                if isinstance(gpus, list) and gpus:
                    adv_rows = []

                    for gpu in gpus:
                        try:
                            gpu_index = int(gpu.get("gpu_index"))
                        except Exception:
                            gpu_index = len(adv_rows)

                        sm_active = gpu.get("sm_active")
                        sm_occupancy = gpu.get("sm_occupancy")
                        tensor_active = gpu.get("tensor_active")
                        fp64_active = gpu.get("fp64_active")
                        fp32_active = gpu.get("fp32_active")
                        fp16_active = gpu.get("fp16_active")
                        int_active = gpu.get("int_active")
                        dram_active = gpu.get("dram_active")

                        def pct_num(v):
                            if v is None:
                                return None
                            try:
                                x = float(v)
                            except Exception:
                                return None
                            if 0.0 <= x <= 1.0:
                                x *= 100.0
                            if x < 0:
                                x = 0.0
                            if x > 100:
                                x = 100.0
                            return x

                        pipe_vals = [
                            pct_num(tensor_active),
                            pct_num(fp64_active),
                            pct_num(fp32_active),
                            pct_num(fp16_active),
                            pct_num(int_active),
                        ]
                        pipe_vals = [v for v in pipe_vals if v is not None]
                        instr_throughput = max(pipe_vals) if pipe_vals else None
                        sol = None
                        dram_pct = pct_num(dram_active)
                        if instr_throughput is not None and dram_pct is not None:
                            sol = max(instr_throughput, dram_pct)
                        elif instr_throughput is not None:
                            sol = instr_throughput
                        elif dram_pct is not None:
                            sol = dram_pct

                        adv_rows.append(
                            {
                                "GPU": gpu_index,
                                "sm_active": fmt_percent(sm_active),
                                "sm_occupancy": fmt_percent(sm_occupancy),
                                "instruction_throughput": fmt_percent(instr_throughput),
                                "sol": fmt_percent(sol),
                                "tensor_active": fmt_percent(tensor_active),
                                "fp64_active": fmt_percent(fp64_active),
                                "fp32_active": fmt_percent(fp32_active),
                                "fp16_active": fmt_percent(fp16_active),
                            }
                        )

                    adv_df = pd.DataFrame(adv_rows)
                    advanced_supported = False
                    try:
                        if not adv_df.empty:
                            metric_cols = [c for c in adv_df.columns if c != "GPU"]
                            for col in metric_cols:
                                values = adv_df[col].astype(str).tolist()
                                if any(v not in {"N/A", "-", ""} for v in values):
                                    advanced_supported = True
                                    break
                    except Exception:
                        advanced_supported = False

                    system_info["advanced_source"] = "dcgm"
                    system_info["advanced_source_detail"] = payload.get("connection") or "N/A"
                    system_info["advanced_metrics"] = adv_df
                    system_info["advanced_supported"] = advanced_supported
        except Exception:
            # DCGM is optional; ignore failures.
            pass
        return stats, system_info

    def get_system_stats(self) -> dict:
        """Get system statistics: CPU cores, CPU usage, memory usage, and swap usage.

        Returns:
            dict: System statistics with keys:
                - cpu_cores: Number of CPU cores
                - cpu_percent: Total CPU utilization percentage
                - mem_used_gb: Used memory in GB
                - mem_total_gb: Total memory in GB
                - swap_used_gb: Used swap in GB
                - swap_total_gb: Total swap in GB
        """
        result = {
            "cpu_cores": 0,
            "cpu_percent": 0.0,
            "mem_used_gb": 0.0,
            "mem_total_gb": 0.0,
            "swap_used_gb": 0.0,
            "swap_total_gb": 0.0,
        }

        try:
            # Get CPU cores - try Linux first, then macOS
            cpu_output = self.execute_command("nproc")
            if cpu_output and cpu_output.strip().isdigit():
                result["cpu_cores"] = int(cpu_output.strip())
            else:
                # Try macOS sysctl
                cpu_output = self.execute_command("sysctl -n hw.ncpu")
                if cpu_output and cpu_output.strip().isdigit():
                    result["cpu_cores"] = int(cpu_output.strip())

            # Get CPU utilization - try Linux first
            cpu_usage_output = self.execute_command(
                "grep 'cpu ' /proc/stat | awk '{usage=($2+$4)*100/($2+$4+$5)} END {print usage}'"
            )
            if cpu_usage_output and cpu_usage_output.strip():
                try:
                    result["cpu_percent"] = float(cpu_usage_output.strip())
                except ValueError:
                    pass
            else:
                # Try macOS - use top for CPU usage (user + sys)
                cpu_usage_output = self.execute_command(
                    "top -l 1 -n 0 | grep 'CPU usage' | awk '{print $3, $5}' | tr -d '%,'"
                )
                if cpu_usage_output and cpu_usage_output.strip():
                    try:
                        parts = cpu_usage_output.strip().split()
                        if len(parts) >= 2:
                            user_cpu = float(parts[0])
                            sys_cpu = float(parts[1])
                            result["cpu_percent"] = user_cpu + sys_cpu
                    except ValueError:
                        pass

            # Get memory info - try Linux first
            mem_output = self.execute_command(
                "grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo"
            )
            if mem_output and mem_output.strip():
                mem_info = {}
                for line in mem_output.strip().split("\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        # Extract numeric value (in kB)
                        value = value.strip().split()[0]
                        try:
                            mem_info[key.strip()] = int(value)
                        except ValueError:
                            pass

                mem_total_kb = mem_info.get("MemTotal", 0)
                mem_available_kb = mem_info.get("MemAvailable", 0)
                swap_total_kb = mem_info.get("SwapTotal", 0)
                swap_free_kb = mem_info.get("SwapFree", 0)

                result["mem_total_gb"] = mem_total_kb / (1024 * 1024)
                result["mem_used_gb"] = (mem_total_kb - mem_available_kb) / (1024 * 1024)
                result["swap_total_gb"] = swap_total_kb / (1024 * 1024)
                result["swap_used_gb"] = (swap_total_kb - swap_free_kb) / (1024 * 1024)
            else:
                # Try macOS - use sysctl for memory
                mem_total_output = self.execute_command("sysctl -n hw.memsize")
                if mem_total_output and mem_total_output.strip().isdigit():
                    mem_total_bytes = int(mem_total_output.strip())
                    result["mem_total_gb"] = mem_total_bytes / (1024 * 1024 * 1024)

                    # Get memory usage from vm_stat on macOS
                    vm_stat_output = self.execute_command("vm_stat")
                    if vm_stat_output:
                        page_size = 4096  # Default page size
                        pages_free = 0
                        pages_inactive = 0
                        pages_speculative = 0

                        for line in vm_stat_output.split("\n"):
                            if "page size of" in line:
                                try:
                                    page_size = int(line.split()[-2])
                                except (ValueError, IndexError):
                                    pass
                            elif "Pages free:" in line:
                                try:
                                    pages_free = int(line.split()[-1].rstrip('.'))
                                except (ValueError, IndexError):
                                    pass
                            elif "Pages inactive:" in line:
                                try:
                                    pages_inactive = int(line.split()[-1].rstrip('.'))
                                except (ValueError, IndexError):
                                    pass
                            elif "Pages speculative:" in line:
                                try:
                                    pages_speculative = int(line.split()[-1].rstrip('.'))
                                except (ValueError, IndexError):
                                    pass

                        available_bytes = (pages_free + pages_inactive + pages_speculative) * page_size
                        result["mem_used_gb"] = (mem_total_bytes - available_bytes) / (1024 * 1024 * 1024)

                # Get swap info on macOS
                swap_output = self.execute_command("sysctl -n vm.swapusage")
                if swap_output:
                    # Format: "total = 2048.00M  used = 1024.00M  free = 1024.00M"
                    for part in swap_output.split():
                        if part.endswith("M"):
                            try:
                                value = float(part[:-1])
                                # Determine which field based on position
                            except ValueError:
                                pass
                    # Parse more carefully
                    parts = swap_output.split()
                    for i, part in enumerate(parts):
                        if part == "total" and i + 2 < len(parts):
                            try:
                                val = parts[i + 2].rstrip("M")
                                result["swap_total_gb"] = float(val) / 1024
                            except (ValueError, IndexError):
                                pass
                        elif part == "used" and i + 2 < len(parts):
                            try:
                                val = parts[i + 2].rstrip("M")
                                result["swap_used_gb"] = float(val) / 1024
                            except (ValueError, IndexError):
                                pass

        except Exception as e:
            logging.debug(msg=f"Failed to get system stats: {e}")

        return result

    def get_client(self):
        """Return the client object"""
        return self
    
    def get_process_summary(self, gpu_stats=None, detailed: bool = False):
        """Get detailed GPU processes information with user summary.

        With `detailed`, one extra batched `ps` call per host enriches every GPU
        process with htop-style fields (CPU/MEM share, RSS, elapsed time, state,
        thread count) and the full command line.
        """
        def safe_get_text(element, path, default="N/A"):
            """Safely get text from XML element, return default if not found"""
            if element is None:
                return default
            found = element.find(path)
            return found.text if found is not None else default
        
        try:
            # Use provided gpu_stats if available, otherwise get fresh data
            if gpu_stats is None:
                stats, _ = self.get_full_gpu_info()
            else:
                stats = gpu_stats
            
            process_entries = []
            pids = []
            all_pids = []

            # First pass: extract processes and collect all pids
            for idx, row in stats.iterrows():
                processes_element = row.get("processes")
                try:
                    gpu_index = int(row.get("gpu_index", idx))
                except (TypeError, ValueError):
                    gpu_index = idx

                native_processes = (
                    processes_element if isinstance(processes_element, list) else None
                )
                if native_processes is not None:
                    extracted_processes = [
                        process for process in native_processes if isinstance(process, dict)
                    ]
                elif hasattr(processes_element, "findall"):
                    extracted_processes = []
                    for process_info in processes_element.findall("process_info"):
                        extracted_processes.append(
                            {
                                "pid": safe_get_text(process_info, "pid", "N/A"),
                                "process_name": safe_get_text(
                                    process_info, "process_name", "N/A"
                                ),
                                "used_memory": safe_get_text(
                                    process_info, "used_memory", "0 MiB"
                                ),
                                "gpu_instance_id": safe_get_text(
                                    process_info, "gpu_instance_id", "N/A"
                                ),
                                "compute_instance_id": safe_get_text(
                                    process_info, "compute_instance_id", "N/A"
                                ),
                                "type": safe_get_text(process_info, "type", "N/A"),
                                "username": safe_get_text(
                                    process_info, "username", None
                                ),
                            }
                        )
                else:
                    extracted_processes = []

                for process in extracted_processes:
                    pid = process.get("pid", "N/A")
                    used_memory = process.get("used_memory", "0 MiB")
                    username = process.get("username")
                    gpu_instance_id = process.get("gpu_instance_id")
                    compute_instance_id = process.get("compute_instance_id")

                    memory_value = 0
                    if used_memory != "N/A":
                        try:
                            memory_value = int(
                                float(str(used_memory).replace("MiB", "").strip())
                            )
                        except (TypeError, ValueError):
                            memory_value = 0

                    pid_str = str(pid).strip()
                    if pid_str and pid_str != "N/A":
                        all_pids.append(pid_str)
                        if not username or username == "N/A":
                            pids.append(pid_str)

                    process_entries.append(
                        {
                            "gpu_instance_id": (
                                gpu_instance_id
                                if gpu_instance_id is not None
                                else "N/A"
                            ),
                            "compute_instance_id": (
                                compute_instance_id
                                if compute_instance_id is not None
                                else "N/A"
                            ),
                            "pid": pid,
                            "type": process.get("type") or "N/A",
                            "process_name": process.get("process_name") or "N/A",
                            "used_memory": used_memory,
                            "username": username,
                            "gpu_index": gpu_index,
                            "_memory_value": memory_value,
                        }
                    )

            pid_details = self.get_pid_process_info(all_pids) if detailed else {}
            missing_user_pids = [
                pid_str
                for pid_str in pids
                if not (pid_details.get(pid_str) or {}).get("username")
            ]
            pid_to_user = self.get_pid_user_map(missing_user_pids)

            all_processes = []
            user_memory_summary = {}
            for entry in process_entries:
                pid_str = str(entry.get("pid", "")).strip()
                details = pid_details.get(pid_str) or {}
                username = entry.get("username")
                if not username or username == "N/A":
                    username = details.get("username")
                if not username or username == "N/A":
                    username = (
                        pid_to_user.get(pid_str, "N/A")
                        if pid_str and pid_str != "N/A"
                        else "N/A"
                    )

                all_processes.append(
                    {
                        "gpu_instance_id": entry.get("gpu_instance_id", "N/A"),
                        "compute_instance_id": entry.get("compute_instance_id", "N/A"),
                        "pid": entry.get("pid", "N/A"),
                        "type": entry.get("type", "N/A"),
                        "process_name": entry.get("process_name", "N/A"),
                        "used_memory": entry.get("used_memory", "0 MiB"),
                        "username": username,
                        "gpu_index": entry.get("gpu_index"),
                        "command": details.get("command") or entry.get("process_name", "N/A"),
                        "cpu_percent": details.get("cpu_percent"),
                        "mem_percent": details.get("mem_percent"),
                        "rss_kb": details.get("rss_kb"),
                        "elapsed": details.get("elapsed"),
                        "state": details.get("state"),
                        "threads": details.get("threads"),
                    }
                )

                memory_value = entry.get("_memory_value", 0) or 0
                if username != "N/A" and memory_value > 0:
                    user_memory_summary[username] = user_memory_summary.get(username, 0) + memory_value
            
            return all_processes, user_memory_summary
            
        except Exception as e:
            logging.error(msg=f"Failed to get process summary: {e}")
            return [], {}
    
    def format_process_summary_xml(self):
        """Format process summary as XML similar to nvidia-smi output"""
        processes, user_summary = self.get_process_summary()
        
        if not processes:
            return ""
        
        xml_output = []
        xml_output.append("        <processes>")
        
        for process in processes:
            xml_output.append("            <process_info>")
            xml_output.append(f"                <gpu_instance_id>{process['gpu_instance_id']}</gpu_instance_id>")
            xml_output.append(f"                <compute_instance_id>{process['compute_instance_id']}</compute_instance_id>")
            xml_output.append(f"                <pid>{process['pid']}</pid>")
            xml_output.append(f"                <type>{process['type']}</type>")
            xml_output.append(f"                <process_name>{process['process_name']}</process_name>")
            xml_output.append(f"                <used_memory>{process['used_memory']}</used_memory>")
            xml_output.append(f"                <username>{process['username']}</username>")
            xml_output.append("            </process_info>")
        
        xml_output.append("        </processes>")
        
        # Add user memory summary
        if user_summary:
            xml_output.append("        <user_memory_summary>")
            for username, total_memory in user_summary.items():
                xml_output.append("            <user_info>")
                xml_output.append(f"                <username>{username}</username>")
                xml_output.append(f"                <total_memory>{total_memory} MiB</total_memory>")
                xml_output.append("            </user_info>")
            xml_output.append("        </user_memory_summary>")
        
        return "\n".join(xml_output)
    
    def format_user_memory_compact(self, user_summary):
        """Format user memory summary in compact format like 'alice(23082M) gdm(4M)' sorted by memory usage desc"""
        if not user_summary:
            return ""
        
        formatted_users = []
        # Sort by memory usage in descending order
        for username, total_memory in sorted(user_summary.items(), key=lambda x: x[1], reverse=True):
            formatted_users.append(f"{username}({total_memory}M)")
        
        return " ".join(formatted_users)


class RemoteClient(BaseClient):
    def __init__(self, server: ServerInfo):
        super().__init__()
        self.host = server.host
        self.port = server.port
        self.username = server.username
        self.auth = server.auth
        self.description = server.description
        self.password = server.password
        self.identityfile = getattr(server, "identityfile", None)
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        if self.auth in ['auto', 'key']:
            self.client.load_system_host_keys()
        self._nvml_agent_lock = threading.RLock()
        self._nvml_agent_stdin = None
        self._nvml_agent_stdout = None
        self._nvml_agent_stderr = None
        self._nvml_agent_channel = None
    
    def __del__(self):
        try:
            with self._nvml_agent_lock:
                self._close_nvml_agent_locked()
        except Exception:
            pass
        try:
            self.client.close()
            logging.info(msg=f"Connection to {self.host}:{self.port} closed.")
        except Exception:
            pass

    def _close_nvml_agent_locked(self):
        channel = self._nvml_agent_channel
        if channel is not None:
            try:
                if not channel.closed:
                    channel.sendall(b"quit\n")
            except Exception:
                pass

        for stream_name in (
            "_nvml_agent_stdin",
            "_nvml_agent_stdout",
            "_nvml_agent_stderr",
        ):
            stream = getattr(self, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            setattr(self, stream_name, None)

        if channel is not None:
            try:
                channel.close()
            except Exception:
                pass
        self._nvml_agent_channel = None

    def _start_nvml_agent_locked(self):
        stdin, stdout, stderr = self.client.exec_command(
            command=make_nvml_agent_command()
        )
        channel = stdout.channel
        channel.settimeout(10.0)
        self._nvml_agent_stdin = stdin
        self._nvml_agent_stdout = stdout
        self._nvml_agent_stderr = stderr
        self._nvml_agent_channel = channel

    def query_nvml_snapshot(self) -> dict:
        """Query the persistent remote NVML agent, restarting it once on failure."""
        with self._nvml_agent_lock:
            last_error = None
            for _ in range(2):
                try:
                    channel = self._nvml_agent_channel
                    if channel is None or channel.closed or channel.exit_status_ready():
                        self._close_nvml_agent_locked()
                        self._start_nvml_agent_locked()
                        channel = self._nvml_agent_channel

                    channel.sendall(b"snapshot\n")
                    line = self._nvml_agent_stdout.readline()
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", errors="replace")
                    if not line:
                        raise RuntimeError("Remote NVML agent closed its output")
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise ValueError("Remote NVML agent returned a non-object payload")
                    return payload
                except Exception as error:
                    last_error = error
                    self._close_nvml_agent_locked()

            return {
                "ok": False,
                "backend": "ctypes",
                "error": (
                    f"{type(last_error).__name__}: {last_error}"
                    if last_error is not None
                    else "Remote NVML agent failed"
                ),
            }
    
    def _authenticate_with_password(self, max_attempts=3, *, prompt_only: bool = False) -> bool:
        """Attempt password authentication with retry limit.
        
        Args:
            max_attempts: Maximum number of password attempts (default: 3)
            prompt_only: Do not try any configured password; always prompt (default: False)
            
        Returns:
            bool: True if authentication succeeds
            
        """
        for attempt in range(max_attempts):
            try:
                password = None
                if not prompt_only and self.password is not None and attempt == 0:
                    password = self.password
                else:
                    remaining = max_attempts - attempt
                    if attempt > 0:
                        logging.warning(msg=f"Authentication failed. {remaining} attempt(s) remaining.")
                        print(f"  ⚠ Authentication failed. {remaining} attempt(s) remaining.")
                    password = getpass.getpass(prompt=f"Enter password for {self.username}@{self.host}:{self.port} -> ")

                self.client.connect(
                    hostname=self.host,
                    port=self.port,
                    username=self.username,
                    password=password,
                    allow_agent=False,
                    look_for_keys=False,
                )
                self.connected = True
                self.last_connect_error = None
                self.last_error_type = None
                logging.info(msg=f"Connected to {self.host}:{self.port} as {self.username}")
                return True
                    
            except AuthenticationException as e:
                if attempt == max_attempts - 1:
                    logging.error(
                        msg=f"Password authentication failed after {max_attempts} attempts on {self.description}"
                    )
                    self._set_connect_error("Password incorrect", error_type="auth")
                    return False
                continue
            except Exception as e:
                logging.error(msg=f"Password authentication error on {self.description}: {e}")
                self._set_connect_error(str(e), error_type="connect")
                return False

        self._set_connect_error("Password incorrect", error_type="auth")
        return False

    def connect(self) -> bool:
        print(f"Connecting to {self.host}:{self.port} as {self.username}")
        # catch the OSError exception when the host is not reachable
        try:
            identityfile = None
            if self.auth in ("auto", "key") and self.identityfile:
                identityfile = os.path.expanduser(str(self.identityfile))
            if self.auth == "auto":
                # Auto mode: try key-based auth first, then password
                try:
                    self.client.connect(
                        hostname=self.host,
                        port=self.port,
                        username=self.username,
                        allow_agent=False if identityfile else True,
                        look_for_keys=False if identityfile else True,
                        key_filename=identityfile,
                    )
                    self.connected = True
                    self.last_connect_error = None
                    self.last_error_type = None
                    logging.info(msg=f"Connected to {self.host}:{self.port} as {self.username}")
                    return True
                except PasswordRequiredException:
                    if not identityfile:
                        logging.error(msg=f"Key requires passphrase on {self.description}, trying password...")
                        return self._authenticate_with_password()
                    passphrase = getpass.getpass(prompt=f"Enter passphrase for key {identityfile} -> ")
                    self.client.connect(
                        hostname=self.host,
                        port=self.port,
                        username=self.username,
                        allow_agent=False,
                        look_for_keys=False,
                        key_filename=identityfile,
                        passphrase=passphrase,
                    )
                    self.connected = True
                    self.last_connect_error = None
                    self.last_error_type = None
                    logging.info(msg=f"Connected to {self.host}:{self.port} as {self.username}")
                    return True
                except AuthenticationException as e:
                    logging.error(msg=f"Key-based authentication failed on {self.description}, trying password...")
                    # Use the new password authentication method with retry limit
                    return self._authenticate_with_password()
                except NoValidConnectionsError as e:
                    logging.error(msg=f"Connection failed: {e}")
                    self._set_connect_error(str(e), error_type="connect")
                    return False
            elif self.auth == "key":
                # Key-based authentication only (no password fallback)
                try:
                    self.client.connect(
                        hostname=self.host,
                        port=self.port,
                        username=self.username,
                        allow_agent=False if identityfile else True,
                        look_for_keys=False if identityfile else True,
                        key_filename=identityfile,
                    )
                    self.connected = True
                    self.last_connect_error = None
                    self.last_error_type = None
                    logging.info(msg=f"Connected to {self.host}:{self.port} as {self.username} (key auth)")
                    return True
                except PasswordRequiredException:
                    if not identityfile:
                        self._set_connect_error("Key requires passphrase; set `identityfile` or use `auth: password`", error_type="auth")
                        return False
                    passphrase = getpass.getpass(prompt=f"Enter passphrase for key {identityfile} -> ")
                    self.client.connect(
                        hostname=self.host,
                        port=self.port,
                        username=self.username,
                        allow_agent=False,
                        look_for_keys=False,
                        key_filename=identityfile,
                        passphrase=passphrase,
                    )
                    self.connected = True
                    self.last_connect_error = None
                    self.last_error_type = None
                    logging.info(msg=f"Connected to {self.host}:{self.port} as {self.username} (key auth)")
                    return True
                except AuthenticationException as e:
                    logging.error(msg=f"Key-based authentication failed on {self.description}: {e}")
                    self._set_connect_error("Key authentication failed", error_type="auth")
                    return False
                except NoValidConnectionsError as e:
                    logging.error(msg=f"Connection failed: {e}")
                    self._set_connect_error(str(e), error_type="connect")
                    return False
            elif self.auth == "password":
                # Password authentication with retry limit
                try:
                    # Password mode: try configured password first, then prompt if needed.
                    return self._authenticate_with_password()
                except NoValidConnectionsError as e:
                    logging.error(msg=f"Connection failed: {e}")
                    self._set_connect_error(str(e), error_type="connect")
                    return False
            else:
                logging.error(msg=f"Unsupported authentication method: {self.auth}, please use 'auto', 'key', or 'password'.")
                self._set_connect_error(f"Unsupported auth method: {self.auth}", error_type="error")
                return False
        except OSError as e:
            logging.error(msg=f"Connection failed: {e}")
            self._set_connect_error(str(e), error_type="connect")
            return False
    
    def execute_command(self, command: str) -> str:
        """Execute command on remote server"""
        stdin, stdout, stderr = self.client.exec_command(command=command)
        result = stdout.read().decode()
        return result
    
    def get_client(self) -> SSHClient:
        return self.client


class LocalClient(BaseClient):
    def __init__(self):
        super().__init__()
        self.host = "localhost"
        self.port = "local"
        self.username = getpass.getuser()
        self.description = f"Local Machine ({self.username}@{self.host})"
        self._nvml_collector = PynvmlCollector()

    def __del__(self):
        try:
            self._nvml_collector.close()
        except Exception:
            pass

    def query_nvml_snapshot(self) -> dict:
        return self._nvml_collector.collect()
        
    def connect(self) -> bool:
        """Local connection is always successful"""
        logging.info(msg=f"Connected to local machine as {self.username}")
        print(f"Connected to local machine as {self.username}")
        self.connected = True
        self.last_connect_error = None
        self.last_error_type = None
        return True
    
    def execute_command(self, command: str) -> str:
        """Execute local command"""
        try:
            # Use shell=True to support pipes and complex commands
            result = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                # Only log at debug level for expected failures on systems without NVIDIA GPUs
                logging.debug(msg=f"Command '{command}' execution failed with return code {result.returncode}")
                return ""
            return result.stdout
        except subprocess.CalledProcessError as e:
            logging.debug(msg=f"Command '{command}' execution failed: {e}")
            return ""
        except Exception as e:
            logging.debug(msg=f"Unexpected error executing command: {e}")
            return ""


class NVClientPool:
    DISPLAY_MODE_NODES = "nodes"
    DISPLAY_MODE_UNIFIED = "unified"
    UNIFIED_TABLE_COLUMNS = (
        "Node",
        "Hostname",
        "GPU",
        "name",
        "util",
        "memory[used/total]",
        "temp",
        "fan",
        "power",
        "rx",
        "tx",
        "processes",
    )
    UNIFIED_TABLE_LABELS = {
        "sel": "",
        "Hostname": "Hostname/IP",
        "name": "Model",
        "util": "Util",
        "memory[used/total]": "VRAM U/T MiB",
        "temp": "Temp",
        "fan": "Fan",
        "power": "Power",
        "rx": "RX",
        "tx": "TX",
        "processes": "Processes",
    }
    # Process panel columns, ordered from "always keep" to "drop first" when the
    # terminal is too narrow to show every htop-style field.
    PROCESS_TABLE_MIN_WIDTHS = {
        "PID": 7,
        "User": 8,
        "Type": 4,
        "VRAM": 9,
        "CPU%": 5,
        "MEM%": 5,
        "RSS": 6,
        "Time": 10,
        "THR": 4,
        "S": 3,
        # Wide enough that narrow terminals drop secondary columns instead of
        # cutting the command line down to a useless stub.
        "Command": 40,
    }
    PROCESS_TABLE_IMPORTANCE = {
        "PID": 0,
        "Command": 1,
        "User": 2,
        "VRAM": 3,
        "CPU%": 4,
        "MEM%": 5,
        "RSS": 6,
        "Time": 7,
        "S": 8,
        "THR": 9,
        "Type": 10,
    }
    UNIFIED_SORT_MODES = ("node", "available", "utilization")
    UNIFIED_SORT_LABELS = {
        "node": "Node",
        "available": "Available",
        "utilization": "Util high",
    }
    UNIFIED_FILTER_MODES = ("all", "available", "busy", "errors")
    UNIFIED_FILTER_LABELS = {
        "all": "All",
        "available": "Available",
        "busy": "Busy",
        "errors": "Errors",
    }

    def __init__(
        self,
        server_list: ServerListInfo,
        *,
        compact: bool = False,
        view_settings=None,
    ):
        """Build the client pool.

        `view_settings` restores the layout persisted in config.yml; passing it
        also enables writing later view changes back to that file.
        """
        self.pool = [LocalClient()]
        if server_list is not None:
            self.pool += [RemoteClient(server) for server in server_list]
        logging.info(msg=f"Initialized pool with {len(self.pool)} clients.")
        self.connect_all()
        self.term = Terminal()
        self.compact = bool(compact)
        self.quit_flag = threading.Event()  # Exit flag for inter-thread communication
        # Collapsible display state - only first server expanded by default
        self.expanded_servers = {0}  # Only first server expanded by default
        self.selected_server = 0  # Currently selected server for navigation
        self._persist_view_enabled = view_settings is not None
        self._default_expansion_applied = False
        self._expansion_touched = False
        settings = nvidb_config.normalize_view_settings(view_settings)
        self.display_mode = (
            self.DISPLAY_MODE_UNIFIED
            if settings["mode"] == "unified"
            else self.DISPLAY_MODE_NODES
        )
        self.unified_detailed = settings["detailed"]
        self.unified_sort_mode = settings["sort"]
        self.unified_filter_mode = settings["filter"]
        self.unified_selected_gpu = 0
        self.unified_show_processes = settings["processes"]
        self.unified_show_trends = settings["trends"]
        self.unified_group_by_node = settings["group_by_node"]
        self.hide_unsupported = settings["hide_unsupported"]
        self.mouse_enabled = settings["mouse"]
        self.unified_focus = False
        self.focus_selected_process = 0
        self._focus_process_count = 0
        self._click_targets = {}
        self._body_click_targets = {}
        self._unified_page_start = 0
        self._unified_gpu_count = 0
        self._unified_page_size = 1
        self._unified_gpu_history = {}
        self._unified_history_lock = threading.Lock()
        self.refresh_needed = threading.Event()  # Flag to trigger immediate refresh after key press
        self.ui_only_refresh = False  # Flag to indicate UI-only refresh (no data fetch)
        self.cached_stats = None  # Cached GPU stats data
        self.cached_raw_stats = {}  # Cached raw stats per client index
        self._cache_lock = threading.Lock()
        self._last_update_time = None
        self._last_fetch_duration = None
        self._last_fetch_error = None
        self._toggle_disabled_servers = set()
    
    def connect_all(self):
        for client in self.pool:
            try:
                client.connect()
            except Exception as e:
                logging.error(msg=f"Failed to connect to {getattr(client, 'description', 'unknown')}: {e}")
                if hasattr(client, "_set_connect_error"):
                    client._set_connect_error(str(e), error_type="connect")

    def test(self):
        pass
    
    def execute_command(self, command):
        for idx, client in enumerate(self.pool):
            # cprint(f"Output on {client.description}", 'yellow')
            # logging.info(msg=f"Executing command on {client.description}")
            result = client.execute_command(command)
            logging.info(msg=colored(f"{client.description}", 'yellow'))
            print(colored(f"{client.description}", 'yellow'))
            print(result)
    
    def execute_command_parse(self, command, type: Literal['csv', 'xml', 'json']='xml'):
        for idx, client in enumerate(self.pool):
            result = client.execute_command(command)
            logging.info(msg=colored(f"{client.description}", 'yellow'))
            # if result is the instance of dict
            if isinstance(result, dict):
                pass
            elif isinstance(result, str):
                if 'xml' == type:
                    result = xml_to_dict(result)
                elif 'csv' == type:
                    result = pd.read_csv(filepath_or_buffer=result, header=0)
                elif 'json' == type:
                    result = json.loads(result)
                else:
                    logging.error(msg=f"Unsupported type: {type}")
            else:
                logging.error(msg=f"Unsupported result type: {type(result)}")
        return result

    def get_all_system_stats(self) -> dict:
        """Get system statistics for all clients in the pool.

        Returns:
            dict: Mapping of client index to system stats dict.
                  Each system stats dict contains:
                  - cpu_cores: Number of CPU cores
                  - cpu_percent: Total CPU utilization percentage
                  - mem_used_gb: Used memory in GB
                  - mem_total_gb: Total memory in GB
                  - swap_used_gb: Used swap in GB
                  - swap_total_gb: Total swap in GB
        """
        result = {}
        for idx, client in enumerate(self.pool):
            try:
                result[idx] = client.get_system_stats()
            except Exception as e:
                logging.warning(f"Failed to get system stats for {client.description}: {e}")
                result[idx] = {}
        return result

    def get_client_gpus_info(self, return_raw: bool = False):
        # Set pandas display options for terminal output
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)  # Auto-fill terminal width
        pd.set_option('display.colheader_justify', 'center')  # Center column headers
        
        stats_str = []
        raw_stats_by_client = {}
        user_memory_by_client = {}
        global_user_memory = {}
        process_details_by_client = {}
        # The htop-style process panel needs one extra `ps` call per host, so it
        # is only collected while that panel is on screen.
        want_process_details = (
            getattr(self, "display_mode", self.DISPLAY_MODE_NODES) == self.DISPLAY_MODE_UNIFIED
            and (
                bool(getattr(self, "unified_show_processes", False))
                or bool(getattr(self, "unified_focus", False))
            )
        )
        for idx, client in enumerate(self.pool):
            result = client.get_full_gpu_info()
            
            # Handle the tuple return from get_full_gpu_info
            if isinstance(result, tuple) and len(result) == 2:
                stats, system_info = result
            else:
                # Fallback for backward compatibility
                stats = result if isinstance(result, pd.DataFrame) else pd.DataFrame()
                system_info = {}

            # Fetch system stats (CPU, memory, swap) and merge into system_info
            if not (isinstance(system_info, dict) and system_info.get("error")):
                try:
                    sys_stats = client.get_system_stats()
                    system_info["system_stats"] = sys_stats
                except Exception as e:
                    logging.warning(f"Failed to get system stats for {client.description}: {e}")

            user_summary_for_client = {}
            
            # Skip processing if stats is empty
            if stats.empty:
                raw_stats_by_client[idx] = (stats.copy() if not stats.empty else stats, system_info)
                stats_str.append((stats, system_info))
                user_memory_by_client[idx] = {}
                process_details_by_client[idx] = {}
                continue
            
            # Optimize rx/tx display - split into two columns
            rx_list = []
            tx_list = []
            for _, row in stats.iterrows():
                rx_val, rx_unit = extract_value_and_unit(row['rx_util'])
                tx_val, tx_unit = extract_value_and_unit(row['tx_util'])
                
                rx_formatted = format_bandwidth(rx_val, rx_unit)
                tx_formatted = format_bandwidth(tx_val, tx_unit)
                
                # Ensure formatted strings don't exceed column width limit
                rx_list.append(rx_formatted[:11] if len(rx_formatted) > 11 else rx_formatted)
                tx_list.append(tx_formatted[:11] if len(tx_formatted) > 11 else tx_formatted)
            
            stats['rx'] = rx_list
            stats['tx'] = tx_list
            stats['power'] = [f"{row['power_state']} {'/'.join(extract_numbers(row['power_draw']))}/{'/'.join(extract_numbers(row['current_power_limit']))}" for _, row in stats.iterrows()]
            stats['memory[used/total]'] = [f"{'/'.join(extract_numbers(row['used']))}/{'/'.join(extract_numbers(row['total']))}" for _, row in stats.iterrows()]

            # Add process information as a column (batch pid->user lookup to avoid per-process SSH calls)
            process_list = []
            try:
                all_processes, user_summary_for_client = client.get_process_summary(
                    stats,
                    detailed=want_process_details,
                )

                per_gpu_user_summary = {}
                per_gpu_process_details = {}
                for proc in all_processes:
                    gpu_idx = proc.get("gpu_index")
                    gpu_key = str(gpu_idx)
                    username = proc.get("username")
                    used_memory = proc.get("used_memory", "0 MiB")
                    per_gpu_process_details.setdefault(gpu_key, []).append(
                        {
                            "pid": proc.get("pid", "N/A"),
                            "username": username or "N/A",
                            "used_memory": used_memory,
                            "type": proc.get("type", "N/A"),
                            "process_name": proc.get("process_name", "N/A"),
                            "command": proc.get("command") or proc.get("process_name", "N/A"),
                            "cpu_percent": proc.get("cpu_percent"),
                            "mem_percent": proc.get("mem_percent"),
                            "rss_kb": proc.get("rss_kb"),
                            "elapsed": proc.get("elapsed"),
                            "state": proc.get("state"),
                            "threads": proc.get("threads"),
                        }
                    )

                    if not username or username == "N/A":
                        continue
                    try:
                        memory_value = int(str(used_memory).replace("MiB", "").strip())
                    except Exception:
                        memory_value = 0
                    if memory_value <= 0:
                        continue

                    gpu_summary = per_gpu_user_summary.setdefault(gpu_idx, {})
                    gpu_summary[username] = gpu_summary.get(username, 0) + memory_value

                for gpu_idx, _row in stats.iterrows():
                    user_summary = per_gpu_user_summary.get(gpu_idx, {})
                    if user_summary:
                        process_list.append(client.format_user_memory_compact(user_summary))
                    else:
                        process_list.append("-")
                process_details_by_client[idx] = per_gpu_process_details
            except Exception as e:
                logging.warning(f"Failed to get process info: {e}")
                process_list = ["-" for _ in range(len(stats))]
                user_summary_for_client = {}
                process_details_by_client[idx] = {}
            
            stats['processes'] = process_list

            # rename columns: product_name -> name, gpu_temp -> temp, fan_speed -> fan, memory_util -> mem_util, gpu_util -> util, gpu_index -> GPU
            stats = stats.rename(columns={'product_name': 'name', 'gpu_temp': 'temp', 'fan_speed': 'fan', 'memory_util': 'mem_util', 'gpu_util': 'util', 'gpu_index': 'GPU'})
            
            # replace the NVIDIA/GeForce with "" in name column
            stats['name'] = stats['name'].str.replace('NVIDIA', '').str.replace('GeForce', '').str.strip()
            
            # remove rows: product_architecture, rx_util, tx_util, power_state, power_draw, current_power_limit, used, total, free
            # but keep the new processes column
            columns_to_drop = ['product_architecture', 'rx_util', 'tx_util', 'power_state', 'power_draw', 'current_power_limit', 'used', 'total', 'free']
            # Only drop columns that exist in the DataFrame
            columns_to_drop = [col for col in columns_to_drop if col in stats.columns]
            stats = stats.drop(columns=columns_to_drop)
            
            # Reorder columns: move mem_util before memory[used/total] and processes at the end
            if 'processes' in stats.columns:
                # Define desired column order
                desired_order = ['GPU', 'name', 'fan', 'util', 'temp', 'rx', 'tx', 'power', 'mem_util', 'memory[used/total]', 'processes']
                # Only keep columns that exist in stats
                ordered_columns = [col for col in desired_order if col in stats.columns]
                # Add any remaining columns that weren't in desired_order
                remaining_columns = [col for col in stats.columns if col not in ordered_columns]
                stats = stats[ordered_columns + remaining_columns]

            stats_str.append((stats, system_info))

            # Cache processed table (not raw XML) and per-user memory stats for this client
            raw_stats_by_client[idx] = (stats.copy() if not stats.empty else stats, system_info)
            user_memory_by_client[idx] = dict(user_summary_for_client or {})
            for username, total_mib in (user_summary_for_client or {}).items():
                try:
                    total_mib_int = int(total_mib)
                except Exception:
                    continue
                if total_mib_int <= 0:
                    continue
                global_user_memory[username] = global_user_memory.get(username, 0) + total_mib_int

        raw_stats_by_client["_nvidb"] = {
            "user_memory_by_client": user_memory_by_client,
            "user_memory_global": global_user_memory,
            "process_details_by_client": process_details_by_client,
        }
        # reformat the str into a single string with fixed width formatting
        formatted_stats = []
        for client, (stats, system_info) in zip(self.pool, stats_str):
            # Create formatted table display (or error panel)
            if isinstance(system_info, dict) and system_info.get("error"):
                error_panel = self._format_error_panel(
                    system_info.get("error", "Error"),
                    error_type=system_info.get("error_type"),
                )
                formatted_stats.append(f"\n{colored(client.description, 'yellow')}\n{error_panel}")
                continue

            formatted_table = self._format_fixed_width_table(stats, border=True)

            system_info_header = ""
            if system_info:
                source = system_info.get("data_source", "N/A")
                source_detail = system_info.get("data_source_detail")
                if source_detail and source_detail not in {"N/A", "-", ""}:
                    source_display = f"{source} ({source_detail})"
                else:
                    source_display = str(source)
                # Surface DCGM status: it is easy to mistake a hidden advanced table
                # for "DCGM not connected" when profiling fields are just unsupported
                # (DCP metrics are datacenter-GPU only).
                advanced_display = ""
                adv_source = system_info.get("advanced_source")
                if adv_source:
                    if system_info.get("advanced_supported") is True:
                        adv_detail = system_info.get("advanced_source_detail")
                        if adv_detail and adv_detail not in {"N/A", "-", ""}:
                            advanced_display = f" | Advanced: {adv_source} ({adv_detail})"
                        else:
                            advanced_display = f" | Advanced: {adv_source}"
                    else:
                        advanced_display = f" | Advanced: {adv_source} (profiling unavailable)"
                system_info_header = (
                    f"Driver: {system_info.get('driver_version', 'N/A')} | "
                    f"CUDA: {system_info.get('cuda_version', 'N/A')} | "
                    f"GPUs: {system_info.get('attached_gpus', '0')} | "
                    f"Source: {source_display}{advanced_display}\n"
                )

            advanced_block = ""
            advanced_supported = (
                isinstance(system_info, dict) and system_info.get("advanced_supported") is True
            )
            advanced_df = system_info.get("advanced_metrics") if isinstance(system_info, dict) else None
            if advanced_supported and isinstance(advanced_df, pd.DataFrame) and not advanced_df.empty:
                try:
                    sub_blocks = ["Advanced (DCGM)"]
                    for title, cols in ADVANCED_METRIC_GROUPS:
                        cols_present = present_columns(advanced_df.columns, list(cols))
                        if len(cols_present) < 2:
                            continue
                        sub_df = advanced_df[cols_present].copy()
                        sub_table = self._format_fixed_width_table(sub_df, border=True)
                        sub_blocks.append(f"{title}\n{sub_table}")

                    advanced_block = "\n" + "\n".join(sub_blocks)
                except Exception:
                    advanced_block = ""

            formatted_stats.append(
                f"\n{colored(client.description, 'yellow')}\n{system_info_header}{formatted_table}{advanced_block}"
            )
        if return_raw:
            return formatted_stats, raw_stats_by_client
        return formatted_stats

    def _client_table_identity(self, client_index):
        """Return compact node and hostname labels for the unified TUI table."""
        client = self.pool[client_index]
        description = str(getattr(client, "description", "") or "").strip()
        configured_host = str(getattr(client, "host", "") or "").strip()
        is_local = getattr(client, "port", None) == "local" or isinstance(client, LocalClient)

        if is_local:
            try:
                hostname = socket.gethostname().strip()
            except Exception:
                hostname = ""
            return "Local", hostname or configured_host or "localhost"

        node = description or configured_host or f"Node {client_index + 1}"
        return node, configured_host or "N/A"

    def _build_unified_gpu_table(self, raw_stats_by_client):
        """Combine all available per-node GPU rows into one display table."""
        frames = []
        raw_stats_by_client = raw_stats_by_client if isinstance(raw_stats_by_client, dict) else {}

        for idx in range(len(self.pool)):
            entry = raw_stats_by_client.get(idx)
            if not isinstance(entry, tuple) or len(entry) != 2:
                continue
            stats, _system_info = entry
            if not isinstance(stats, pd.DataFrame) or stats.empty:
                continue

            node, hostname = self._client_table_identity(idx)
            table = stats.copy()
            table["Node"] = node
            table["Hostname"] = hostname
            columns = [column for column in self.UNIFIED_TABLE_COLUMNS if column in table.columns]
            frames.append(table[columns])

        if not frames:
            return pd.DataFrame(columns=list(self.UNIFIED_TABLE_COLUMNS))
        return pd.concat(frames, ignore_index=True, sort=False).fillna("N/A")

    @staticmethod
    def _extract_metric_number(value):
        """Return the first numeric component of a displayed metric."""
        if value is None:
            return None
        try:
            numbers = extract_numbers(str(value))
            return float(numbers[0]) if numbers else None
        except (TypeError, ValueError, IndexError):
            return None

    def _unified_gpu_capacity(self, row):
        """Return utilization and VRAM values used by summaries and sorting."""
        utilization = self._extract_metric_number(row.get("util"))
        memory_value = str(row.get("memory[used/total]", "") or "")
        used_mib = total_mib = None
        if "/" in memory_value:
            used_value, total_value = memory_value.split("/", 1)
            used_mib = self._extract_metric_number(used_value)
            total_mib = self._extract_metric_number(total_value)

        memory_percent = None
        free_mib = None
        if used_mib is not None and total_mib is not None and total_mib > 0:
            memory_percent = max(0.0, min(100.0, used_mib / total_mib * 100))
            free_mib = max(0.0, total_mib - used_mib)

        available = (
            utilization is not None
            and utilization < 5
            and memory_percent is not None
            and memory_percent < 10
        )
        return {
            "utilization": utilization,
            "used_mib": used_mib,
            "total_mib": total_mib,
            "free_mib": free_mib,
            "memory_percent": memory_percent,
            "available": available,
            "busy": utilization is not None and utilization >= 50,
        }

    def _get_unified_sort_mode(self):
        mode = getattr(self, "unified_sort_mode", "node")
        return mode if mode in self.UNIFIED_SORT_MODES else "node"

    def _get_unified_filter_mode(self):
        mode = getattr(self, "unified_filter_mode", "all")
        return mode if mode in self.UNIFIED_FILTER_MODES else "all"

    def _filter_unified_gpu_table(self, table):
        """Filter unified GPU rows by availability or load state."""
        mode = self._get_unified_filter_mode()
        if table.empty or mode == "all":
            return table.copy()
        if mode == "errors":
            return table.iloc[0:0].copy()

        matches = []
        for _, row in table.iterrows():
            capacity = self._unified_gpu_capacity(row)
            matches.append(
                capacity["available"]
                if mode == "available"
                else capacity["busy"]
            )
        return table.loc[matches].reset_index(drop=True)

    def _sort_unified_gpu_table(self, table):
        """Sort unified rows without changing the cached source table."""
        mode = self._get_unified_sort_mode()
        if table.empty or mode == "node":
            return table.copy()

        sorted_table = table.copy()
        capacity = [
            self._unified_gpu_capacity(row)
            for _, row in sorted_table.iterrows()
        ]
        sorted_table["_nvidb_order"] = range(len(sorted_table))
        sorted_table["_nvidb_available"] = [
            1 if values["available"] else 0 for values in capacity
        ]
        sorted_table["_nvidb_util"] = [
            values["utilization"]
            if values["utilization"] is not None
            else (-1 if mode == "utilization" else 101)
            for values in capacity
        ]
        sorted_table["_nvidb_memory"] = [
            values["memory_percent"]
            if values["memory_percent"] is not None
            else (-1 if mode == "utilization" else 101)
            for values in capacity
        ]
        sorted_table["_nvidb_free"] = [
            values["free_mib"] if values["free_mib"] is not None else -1
            for values in capacity
        ]

        if mode == "available":
            sort_columns = [
                "_nvidb_available",
                "_nvidb_util",
                "_nvidb_free",
                "_nvidb_memory",
                "_nvidb_order",
            ]
            ascending = [False, True, False, True, True]
        else:
            sort_columns = [
                "_nvidb_util",
                "_nvidb_memory",
                "_nvidb_order",
            ]
            ascending = [False, False, True]

        sorted_table = sorted_table.sort_values(
            sort_columns,
            ascending=ascending,
            kind="stable",
        )
        return sorted_table.loc[:, table.columns].reset_index(drop=True)

    def _format_unified_capacity_summary(self, table):
        """Format cluster-wide availability and memory capacity."""
        if table.empty:
            return "Capacity: no GPU data"

        capacity = [
            self._unified_gpu_capacity(row)
            for _, row in table.iterrows()
        ]
        available_count = sum(values["available"] for values in capacity)
        busy_count = sum(values["busy"] for values in capacity)
        known_utilization = [
            values["utilization"]
            for values in capacity
            if values["utilization"] is not None
        ]
        average_utilization = (
            sum(known_utilization) / len(known_utilization)
            if known_utilization
            else None
        )
        known_memory = [
            values
            for values in capacity
            if values["used_mib"] is not None and values["total_mib"] is not None
        ]
        used_mib = sum(values["used_mib"] for values in known_memory)
        total_mib = sum(values["total_mib"] for values in known_memory)
        free_mib = max(0.0, total_mib - used_mib)

        try:
            terminal_width = os.get_terminal_size().columns
        except OSError:
            terminal_width = 80

        average_display = (
            f"{average_utilization:.0f}%"
            if average_utilization is not None
            else "N/A"
        )
        if total_mib > 0 and terminal_width >= 100:
            memory_percent = used_mib / total_mib * 100
            summary = (
                f"Capacity: available {available_count}/{len(table)} | "
                f"busy {busy_count} | avg util {average_display} | "
                f"VRAM {used_mib / 1024:.1f}/{total_mib / 1024:.1f} GiB "
                f"({memory_percent:.0f}%) | free {free_mib / 1024:.1f} GiB"
            )
        elif total_mib > 0:
            summary = (
                f"Capacity: avail {available_count}/{len(table)} | "
                f"busy {busy_count} | avg {average_display} | "
                f"VRAM {used_mib / 1024:.0f}/{total_mib / 1024:.0f}G | "
                f"free {free_mib / 1024:.0f}G"
            )
        else:
            summary = (
                f"Capacity: avail {available_count}/{len(table)} | "
                f"busy {busy_count} | avg {average_display} | VRAM N/A"
            )

        if len(summary) > terminal_width:
            return summary[: max(0, terminal_width - 3)] + "..."
        return summary

    def _unified_grouping_active(self):
        """Group rows into node blocks only while the table follows node order."""
        return (
            bool(getattr(self, "unified_group_by_node", True))
            and self._get_unified_sort_mode() == "node"
        )

    def _format_unified_node_band(self, node, hostname, rows):
        """Return (label, stats) describing one node's block of GPU rows."""
        capacity = [self._unified_gpu_capacity(row) for row in rows]
        count = len(capacity)
        available = sum(1 for values in capacity if values["available"])
        utilizations = [
            values["utilization"]
            for values in capacity
            if values["utilization"] is not None
        ]
        used_mib = sum(
            values["used_mib"] for values in capacity if values["used_mib"] is not None
        )
        total_mib = sum(
            values["total_mib"] for values in capacity if values["total_mib"] is not None
        )

        parts = [
            f"{count} GPU" if count == 1 else f"{count} GPUs",
            f"free {available}",
            (
                f"avg {sum(utilizations) / len(utilizations):.0f}%"
                if utilizations
                else "avg N/A"
            ),
        ]
        if total_mib > 0:
            parts.append(f"VRAM {used_mib / 1024:.0f}/{total_mib / 1024:.0f}G")
        return f"{node} ({hostname})", " | ".join(parts)

    def _unified_section_headers(self, visible_table, scope_table):
        """Map visible row index -> node band text for the grouped views."""
        headers = {}
        if (
            not self._unified_grouping_active()
            or visible_table.empty
            or "Node" not in visible_table.columns
        ):
            return headers

        def identity(row):
            return str(row.get("Node", "")), str(row.get("Hostname", ""))

        previous_key = None
        for position, (_, row) in enumerate(visible_table.iterrows()):
            key = identity(row)
            if key == previous_key:
                continue
            previous_key = key
            node_rows = [
                node_row
                for _, node_row in scope_table.iterrows()
                if identity(node_row) == key
            ]
            headers[position] = self._format_unified_node_band(
                key[0],
                key[1],
                node_rows or [row],
            )
        return headers

    def _paginate_unified_gpu_table(self, table, *, detailed):
        """Return the visible GPU page and selected row within that page."""
        try:
            terminal_height = os.get_terminal_size().lines
        except OSError:
            terminal_height = 24

        show_processes = bool(getattr(self, "unified_show_processes", False))
        show_trends = bool(getattr(self, "unified_show_trends", False))
        extra_lines = (
            (8 if show_processes else 0)
            + (5 if show_trends else 0)
            # Room for the "filter is hiding GPUs" warning line.
            + (1 if self._get_unified_filter_mode() != "all" else 0)
        )
        # Node bands take screen space too: two extra lines per block in the
        # detailed view (the block reuses one card border), one otherwise.
        group_count = 0
        if (
            self._unified_grouping_active()
            and not table.empty
            and "Node" in table.columns
        ):
            group_count = len(table[["Node", "Hostname"]].drop_duplicates())
        if detailed:
            reserved_lines = 10 + extra_lines + group_count * 2
            page_size = max(1, (terminal_height - reserved_lines) // 4)
        else:
            reserved_lines = 12 + extra_lines + group_count
            page_size = max(1, terminal_height - reserved_lines)

        total = len(table)
        selected = int(getattr(self, "unified_selected_gpu", 0) or 0)
        selected = max(0, min(selected, max(0, total - 1)))
        self.unified_selected_gpu = selected
        self._unified_gpu_count = total
        self._unified_page_size = page_size

        if total == 0:
            self._unified_page_start = 0
            return table.copy(), None, ""

        page_start = (selected // page_size) * page_size
        self._unified_page_start = page_start
        page_end = min(total, page_start + page_size)
        visible_table = table.iloc[page_start:page_end].reset_index(drop=True)
        selected_on_page = selected - page_start
        page_status = f"Rows {page_start + 1}-{page_end}/{total}"
        return visible_table, selected_on_page, page_status

    def _get_unified_process_details(self, raw_stats_by_client, selected_row):
        """Return cached process rows for one selected unified GPU."""
        if selected_row is None:
            return []
        node = str(selected_row.get("Node", ""))
        hostname = str(selected_row.get("Hostname", ""))
        client_index = None
        for index in range(len(self.pool)):
            client_node, client_hostname = self._client_table_identity(index)
            if client_node == node and client_hostname == hostname:
                client_index = index
                break
        if client_index is None:
            return []

        meta = (
            raw_stats_by_client.get("_nvidb", {})
            if isinstance(raw_stats_by_client, dict)
            else {}
        )
        process_details_by_client = (
            meta.get("process_details_by_client", {})
            if isinstance(meta, dict)
            else {}
        )
        client_details = process_details_by_client.get(client_index, {})
        if not isinstance(client_details, dict):
            return []
        gpu_key = str(selected_row.get("GPU", ""))
        processes = client_details.get(gpu_key, [])
        return [
            process
            for process in processes
            if isinstance(process, dict)
        ]

    @staticmethod
    def _format_memory_kb(value):
        """Render a KiB reading from `ps` as a compact K/M/G string."""
        if value is None:
            return "-"
        try:
            kib = float(value)
        except (TypeError, ValueError):
            return "-"
        if kib >= 1024 * 1024:
            return f"{kib / (1024 * 1024):.1f}G"
        if kib >= 1024:
            return f"{kib / 1024:.0f}M"
        return f"{kib:.0f}K"

    @staticmethod
    def _format_process_percent(value):
        if value is None:
            return "-"
        try:
            return f"{float(value):.1f}"
        except (TypeError, ValueError):
            return "-"

    def _format_process_row(self, process):
        """Build one htop-style row for the unified process panel."""
        threads = process.get("threads")
        try:
            threads_display = "-" if threads is None else str(int(threads))
        except (TypeError, ValueError):
            threads_display = "-"
        return {
            "PID": process.get("pid", "N/A"),
            "User": process.get("username", "N/A"),
            "Type": process.get("type", "N/A"),
            "VRAM": process.get("used_memory", "N/A"),
            "CPU%": self._format_process_percent(process.get("cpu_percent")),
            "MEM%": self._format_process_percent(process.get("mem_percent")),
            "RSS": self._format_memory_kb(process.get("rss_kb")),
            "Time": process.get("elapsed") or "-",
            "THR": threads_display,
            "S": process.get("state") or "-",
            "Command": process.get("command") or process.get("process_name", "N/A"),
        }

    def _format_unified_process_details(
        self,
        raw_stats_by_client,
        selected_row,
    ):
        """Format a width-aware process panel for the selected GPU."""
        if selected_row is None:
            return "Process details: no GPU selected"

        node = selected_row.get("Node", "N/A")
        hostname = selected_row.get("Hostname", "N/A")
        gpu_index = selected_row.get("GPU", "N/A")
        title = f"Processes: {node} ({hostname}) GPU {gpu_index}"
        processes = self._get_unified_process_details(
            raw_stats_by_client,
            selected_row,
        )
        if not processes:
            return f"{title}\nNo active GPU processes"

        processes = sorted(
            processes,
            key=lambda process: (
                self._extract_metric_number(process.get("used_memory")) or 0
            ),
            reverse=True,
        )
        try:
            terminal_size = os.get_terminal_size()
            terminal_width, terminal_height = terminal_size.columns, terminal_size.lines
        except OSError:
            terminal_width, terminal_height = 80, 24
        max_processes = max(1, min(5, terminal_height // 6))
        if getattr(self, "unified_show_trends", False):
            max_processes = min(max_processes, 2)
        visible_processes = processes[:max_processes]
        process_table = pd.DataFrame(
            [self._format_process_row(process) for process in visible_processes]
        )
        rendered_table = self._format_fixed_width_table(
            process_table,
            border=True,
            min_width_overrides=self.PROCESS_TABLE_MIN_WIDTHS,
            importance_overrides=self.PROCESS_TABLE_IMPORTANCE,
            must_keep_columns=("PID", "User", "VRAM", "Command"),
            left_align_columns=("Command",),
            fill_columns=("Command",),
        )
        panel = [title, rendered_table]
        # A table cell rarely fits a training command line, so spell the longest
        # ones out below the table where the full terminal width is available.
        for process in visible_processes:
            command = str(
                process.get("command") or process.get("process_name") or ""
            ).strip()
            if not command or command in rendered_table:
                continue
            panel.append(f"  {process.get('pid', 'N/A')}: {command}"[:terminal_width])
            if len(panel) >= 4:
                break
        hidden_count = len(processes) - len(visible_processes)
        if hidden_count > 0:
            panel.append(f"+ {hidden_count} more processes")
        return "\n".join(panel)

    @staticmethod
    def _unified_gpu_history_key(row):
        return (
            str(row.get("Node", "")),
            str(row.get("Hostname", "")),
            str(row.get("GPU", "")),
        )

    def _record_unified_gpu_history(
        self,
        raw_stats_by_client,
        *,
        timestamp=None,
    ):
        """Record one cached telemetry sample per GPU."""
        table = self._build_unified_gpu_table(raw_stats_by_client)
        if table.empty:
            return
        timestamp = time.time() if timestamp is None else timestamp
        samples = []
        for _, row in table.iterrows():
            capacity = self._unified_gpu_capacity(row)
            samples.append(
                (
                    self._unified_gpu_history_key(row),
                    {
                        "timestamp": timestamp,
                        "utilization": capacity["utilization"],
                        "memory": capacity["memory_percent"],
                        "temperature": self._extract_metric_number(
                            row.get("temp")
                        ),
                    },
                )
            )

        if not hasattr(self, "_unified_history_lock"):
            self._unified_history_lock = threading.Lock()
        if not hasattr(self, "_unified_gpu_history"):
            self._unified_gpu_history = {}
        with self._unified_history_lock:
            for key, sample in samples:
                history = self._unified_gpu_history.setdefault(
                    key,
                    deque(maxlen=60),
                )
                history.append(sample)

    def _get_unified_gpu_history(self, selected_row):
        if selected_row is None:
            return []
        key = self._unified_gpu_history_key(selected_row)
        if not hasattr(self, "_unified_history_lock"):
            return []
        with self._unified_history_lock:
            return list(getattr(self, "_unified_gpu_history", {}).get(key, ()))

    @staticmethod
    def _sparkline(values, *, minimum, maximum, width):
        blocks = "▁▂▃▄▅▆▇█"
        width = max(1, width)
        values = list(values)[-width:]
        if not values:
            return ""
        span = max(1.0, maximum - minimum)
        rendered = []
        for value in values:
            if value is None:
                rendered.append("·")
                continue
            normalized = max(0.0, min(1.0, (float(value) - minimum) / span))
            index = min(len(blocks) - 1, int(round(normalized * (len(blocks) - 1))))
            rendered.append(blocks[index])
        return "".join(rendered)

    def _format_unified_gpu_trends(self, selected_row):
        """Format utilization, VRAM, and temperature history sparklines."""
        if selected_row is None:
            return "Trends: no GPU selected"
        history = self._get_unified_gpu_history(selected_row)
        node = selected_row.get("Node", "N/A")
        gpu_index = selected_row.get("GPU", "N/A")
        title = f"Trends: {node} GPU {gpu_index} | {len(history)}/60 samples"
        if not history:
            return f"{title}\nWaiting for telemetry samples"

        try:
            terminal_width = os.get_terminal_size().columns
        except OSError:
            terminal_width = 80

        def metric_line(label, key, minimum, maximum, unit):
            values = [sample.get(key) for sample in history]
            known = [float(value) for value in values if value is not None]
            if not known:
                return f"{label:<5} N/A"
            current = known[-1]
            average = sum(known) / len(known)
            suffix = f"now {current:.0f}{unit} avg {average:.0f}{unit}"
            spark_width = max(
                8,
                terminal_width - len(label) - len(suffix) - 4,
            )
            spark = self._sparkline(
                values,
                minimum=minimum,
                maximum=maximum,
                width=spark_width,
            )
            line = f"{label:<5} {spark} {suffix}"
            return line[:terminal_width]

        return "\n".join(
            [
                title[:terminal_width],
                metric_line("Util", "utilization", 0, 100, "%"),
                metric_line("VRAM", "memory", 0, 100, "%"),
                metric_line("Temp", "temperature", 20, 100, "C"),
            ]
        )

    def _format_unified_detailed_table(
        self,
        table,
        *,
        selected_row=None,
        section_headers=None,
        row_line_map=None,
    ):
        """Format each GPU as a readable, color-aware three-line card.

        `row_line_map` is filled in with line offset -> row index so a click
        anywhere on a card can be traced back to its GPU.
        """
        if table.empty:
            return "No GPU data available"

        try:
            terminal_width = os.get_terminal_size().columns
        except OSError:
            terminal_width = 80
        table_width = max(20, terminal_width)
        content_width = max(1, table_width - 4)

        def clean(value):
            if value is None:
                return "N/A"
            try:
                if pd.isna(value):
                    return "N/A"
            except (TypeError, ValueError):
                pass
            value = str(value).strip()
            return value if value else "N/A"

        def add_unit(value, unit):
            value = clean(value)
            if value in {"N/A", "-"} or unit.lower() in value.lower():
                return value
            return f"{value} {unit}"

        def truncate(text, width):
            text = str(text)
            if width <= 0:
                return ""
            if len(text) <= width:
                return text
            if width <= 2:
                return text[:width]
            return text[: width - 2] + ".."

        def utilization_status(value):
            percent = self._extract_metric_number(value)
            if percent is None:
                return "UNKNOWN", None
            if percent >= 80:
                return "HIGH", "red"
            if percent >= 50:
                return "BUSY", "yellow"
            if percent >= 5:
                return "ACTIVE", "green"
            return "IDLE", "cyan"

        def memory_color(value):
            value = clean(value)
            if "/" not in value:
                return None
            used, total = value.split("/", 1)
            return get_memory_ratio_color(used, total)

        def make_field(key, text, minimum, color=None, bold=False):
            return {
                "key": key,
                "text": clean(text),
                "minimum": minimum,
                "color": color,
                "bold": bold,
            }

        def fit_fields(fields, *, drop_order=(), shrink_order=()):
            active = [dict(field) for field in fields]
            separator = "  "

            def minimum_total():
                if not active:
                    return 0
                return (
                    sum(min(len(field["text"]), field["minimum"]) for field in active)
                    + len(separator) * (len(active) - 1)
                )

            for key in drop_order:
                if minimum_total() <= content_width:
                    break
                active = [field for field in active if field["key"] != key]

            if not active:
                return " " * content_width

            widths = [len(field["text"]) for field in active]
            excess = (
                sum(widths)
                + len(separator) * (len(active) - 1)
                - content_width
            )
            for key in shrink_order:
                if excess <= 0:
                    break
                for index, field in enumerate(active):
                    if field["key"] != key:
                        continue
                    minimum = min(len(field["text"]), field["minimum"])
                    reducible = max(0, widths[index] - minimum)
                    reduction = min(excess, reducible)
                    widths[index] -= reduction
                    excess -= reduction
                    break

            if excess > 0:
                for index in reversed(range(len(active))):
                    if excess <= 0:
                        break
                    reducible = max(0, widths[index] - 1)
                    reduction = min(excess, reducible)
                    widths[index] -= reduction
                    excess -= reduction

            plain_parts = [
                truncate(field["text"], width)
                for field, width in zip(active, widths)
            ]
            plain_length = (
                sum(len(part) for part in plain_parts)
                + len(separator) * (len(plain_parts) - 1)
            )
            styled_parts = []
            for field, part in zip(active, plain_parts):
                color = field.get("color")
                attrs = ["bold"] if field.get("bold") else None
                styled_parts.append(
                    colored(part, color, attrs=attrs) if color else part
                )

            line = separator.join(styled_parts)
            return line + " " * max(0, content_width - plain_length)

        def progress_bar(percent, width=10):
            """Render a compact block bar; empty when the metric is unknown."""
            if percent is None or table_width < 100:
                return ""
            try:
                value = max(0.0, min(100.0, float(percent)))
            except (TypeError, ValueError):
                return ""
            filled = int(round(value / 100.0 * width))
            if value > 0 and filled == 0:
                filled = 1
            return " [" + "█" * filled + "░" * (width - filled) + "]"

        border = "+" + "-" * (table_width - 2) + "+"
        section_headers = section_headers or {}
        lines = [border]
        for row_index, (_, row) in enumerate(table.iterrows()):
            band = section_headers.get(row_index)
            if band:
                if lines and lines[-1] == border:
                    lines.pop()
                lines.extend(
                    [
                        border,
                        f"| {self._format_section_band(*band, table_width - 4)} |",
                        border,
                    ]
                )
            utilization = clean(row.get("util")).replace(" ", "")
            status, utilization_color = utilization_status(utilization)
            marker = "> " if row_index == selected_row else "  "
            # Node name first: the node is what users scan for before the GPU index.
            gpu_badge = (
                f"{marker}{clean(row.get('Node'))} "
                f"GPU {clean(row.get('GPU'))} [{status}]"
            )
            identity_fields = [
                make_field(
                    "gpu",
                    gpu_badge,
                    20,
                    color=utilization_color,
                    bold=True,
                ),
                make_field("model", f"Model {clean(row.get('name'))}", 18),
                make_field("host", clean(row.get("Hostname")), 13),
            ]

            utilization_percent = self._extract_metric_number(row.get("util"))
            memory_percent = self._unified_gpu_capacity(row)["memory_percent"]
            core_metric_fields = [
                make_field(
                    "util",
                    f"Util {utilization}{progress_bar(utilization_percent)}",
                    8,
                    color=utilization_color,
                    bold=True,
                ),
                make_field(
                    "vram",
                    f"VRAM {add_unit(row.get('memory[used/total]'), 'MiB')}"
                    f"{progress_bar(memory_percent, 8)}",
                    18,
                    color=memory_color(row.get("memory[used/total]")),
                ),
                make_field("temp", f"Temp {clean(row.get('temp'))}", 9),
                make_field(
                    "power",
                    f"Power {add_unit(row.get('power'), 'W')}",
                    18,
                ),
            ]
            auxiliary_fields = [
                make_field("fan", f"Fan {clean(row.get('fan'))}", 8),
                make_field("rx", f"RX {clean(row.get('rx'))}", 11),
                make_field("tx", f"TX {clean(row.get('tx'))}", 11),
                make_field(
                    "proc",
                    f"Proc {clean(row.get('processes'))}",
                    14,
                ),
            ]

            identity_line = fit_fields(
                identity_fields,
                drop_order=("host",),
                shrink_order=("model", "host", "gpu"),
            )
            core_metrics_line = fit_fields(
                core_metric_fields,
                drop_order=("power", "temp"),
                shrink_order=("power", "vram", "temp"),
            )
            auxiliary_line = fit_fields(
                auxiliary_fields,
                drop_order=("tx", "rx", "fan"),
                shrink_order=("proc", "rx", "tx", "fan"),
            )
            if row_line_map is not None:
                for offset in range(3):
                    row_line_map[len(lines) + offset] = row_index
            lines.extend(
                [
                    f"| {identity_line} |",
                    f"| {core_metrics_line} |",
                    f"| {auxiliary_line} |",
                    border,
                ]
            )
        return "\n".join(lines)

    def _get_unified_node_status_lines(
        self,
        raw_stats_by_client,
        last_update_time,
        *,
        errors_only=False,
    ):
        """Describe nodes that cannot contribute rows to the unified table."""
        if last_update_time is None:
            return []

        hide_unsupported = bool(getattr(self, "hide_unsupported", True))
        lines = []
        hidden_count = 0
        raw_stats_by_client = raw_stats_by_client if isinstance(raw_stats_by_client, dict) else {}
        for idx in range(len(self.pool)):
            node, hostname = self._client_table_identity(idx)
            stats, system_info = raw_stats_by_client.get(idx, (pd.DataFrame(), {}))
            if isinstance(system_info, dict) and system_info.get("error"):
                message = system_info.get("error", "Error")
                lines.append(f"! {node} ({hostname}): {message}")
            elif (
                not errors_only
                and (not isinstance(stats, pd.DataFrame) or stats.empty)
            ):
                # Machines without NVIDIA GPUs (e.g. a macOS laptop) would
                # otherwise repeat the same "no data" line on every refresh.
                if hide_unsupported:
                    hidden_count += 1
                    continue
                lines.append(f"- {node} ({hostname}): No GPU data available")
        if hidden_count:
            label = "node" if hidden_count == 1 else "nodes"
            lines.append(
                f"- {hidden_count} {label} without GPU support hidden ([u] to show)"
            )
        return lines

    def _apply_default_expansion(self, raw_stats_by_client, last_update_time):
        """Expand the first node that actually reports GPUs, once data arrives.

        Without this the local machine stays expanded even when it has no
        NVIDIA GPU (macOS, CPU-only hosts), pushing real nodes off screen.
        """
        if last_update_time is None or getattr(self, "_default_expansion_applied", False):
            return
        self._default_expansion_applied = True
        if getattr(self, "_expansion_touched", False):
            return
        if not bool(getattr(self, "hide_unsupported", True)):
            return

        raw_stats_by_client = raw_stats_by_client if isinstance(raw_stats_by_client, dict) else {}
        for idx in range(len(self.pool)):
            stats, _system_info = raw_stats_by_client.get(idx, (pd.DataFrame(), {}))
            if isinstance(stats, pd.DataFrame) and not stats.empty:
                self.expanded_servers = {idx}
                return
        self.expanded_servers = set()

    @staticmethod
    def _screen_line_count(elements):
        """Count the terminal rows a list of frame elements occupies."""
        return sum(len(str(element).split("\n")) for element in elements)

    def _selected_unified_row(self, raw_stats_by_client):
        """Return the currently selected GPU row across filtering and sorting."""
        table = self._sort_unified_gpu_table(
            self._filter_unified_gpu_table(
                self._build_unified_gpu_table(raw_stats_by_client)
            )
        )
        if table.empty:
            return None
        selected = int(getattr(self, "unified_selected_gpu", 0) or 0)
        selected = max(0, min(selected, len(table) - 1))
        self.unified_selected_gpu = selected
        self._unified_gpu_count = len(table)
        return table.iloc[selected]

    def _format_focus_process_block(self, process, *, selected, width):
        """Render one process as a header line plus its wrapped command."""
        threads = process.get("threads")
        try:
            threads_display = "-" if threads is None else str(int(threads))
        except (TypeError, ValueError):
            threads_display = "-"
        head = "  ".join(
            [
                f"{'>' if selected else ' '} PID {process.get('pid', 'N/A')}",
                f"User {process.get('username', 'N/A')}",
                f"Type {process.get('type', 'N/A')}",
                f"VRAM {process.get('used_memory', 'N/A')}",
                f"CPU {self._format_process_percent(process.get('cpu_percent'))}%",
                f"MEM {self._format_process_percent(process.get('mem_percent'))}%",
                f"RSS {self._format_memory_kb(process.get('rss_kb'))}",
                f"Time {process.get('elapsed') or '-'}",
                f"THR {threads_display}",
                f"S {process.get('state') or '-'}",
            ]
        )
        # This view exists to show everything, so narrow terminals wrap the
        # header fields instead of cutting them off.
        lines = [
            colored(part, attrs=["bold"]) if selected else part
            for part in textwrap.wrap(
                head,
                width=max(20, width),
                subsequent_indent="    ",
                break_long_words=False,
                break_on_hyphens=False,
            )
            or [head[:width]]
        ]

        command = str(
            process.get("command") or process.get("process_name") or ""
        ).strip()
        indent = "      "
        wrapped = textwrap.wrap(
            command or "N/A",
            width=max(20, width - len(indent)),
            break_long_words=True,
            break_on_hyphens=False,
        )
        # One pathological command should not push every other process off screen.
        if len(wrapped) > 6:
            wrapped = wrapped[:6]
            wrapped[-1] = wrapped[-1][: max(0, width - len(indent) - 3)] + "..."
        lines.extend(f"{indent}{part}" for part in wrapped)
        return lines

    def _render_unified_focus_lines(self, raw_stats_by_client, last_update_time):
        """Render the drill-down for one GPU: its metrics and full commands."""
        self._body_click_targets = {}
        if last_update_time is None:
            return ["GPU focus", "Loading GPU data..."]

        try:
            terminal_size = os.get_terminal_size()
            width, height = terminal_size.columns, terminal_size.lines
        except OSError:
            width, height = 80, 24

        row = self._selected_unified_row(raw_stats_by_client)
        if row is None:
            self._focus_process_count = 0
            return ["GPU focus", "No GPU to show ([<-] back)"]

        node = row.get("Node", "N/A")
        hostname = row.get("Hostname", "N/A")
        gpu_index = row.get("GPU", "N/A")
        capacity = self._unified_gpu_capacity(row)
        memory_percent = capacity["memory_percent"]
        memory_suffix = (
            f" ({memory_percent:.0f}%)" if memory_percent is not None else ""
        )
        # The title doubles as the "go back" click target, so it says so.
        title = (
            f"< Back | GPU focus: {node} ({hostname}) GPU {gpu_index} | "
            f"{row.get('name', 'N/A')}"
        )
        metrics = " | ".join(
            [
                f"Util {str(row.get('util', 'N/A')).replace(' ', '')}",
                f"VRAM {row.get('memory[used/total]', 'N/A')} MiB{memory_suffix}",
                f"Temp {row.get('temp', 'N/A')}",
                f"Power {row.get('power', 'N/A')} W",
                f"Fan {row.get('fan', 'N/A')}",
            ]
        )

        processes = sorted(
            self._get_unified_process_details(raw_stats_by_client, row),
            key=lambda process: (
                self._extract_metric_number(process.get("used_memory")) or 0
            ),
            reverse=True,
        )
        self._focus_process_count = len(processes)
        selected_process = max(
            0,
            min(
                int(getattr(self, "focus_selected_process", 0) or 0),
                max(0, len(processes) - 1),
            ),
        )
        self.focus_selected_process = selected_process

        header = [
            colored(title[:width], "cyan", attrs=["bold"]),
            metrics[:width],
        ]
        if not processes:
            header.append("Processes: none")
            self._body_click_targets = {0: ("back", None)}
            lines = header + ["No active GPU processes"]
            if getattr(self, "unified_show_trends", False):
                lines.append(self._format_unified_gpu_trends(row))
            return lines

        blocks = [
            self._format_focus_process_block(
                process,
                selected=(index == selected_process),
                width=width,
            )
            for index, process in enumerate(processes)
        ]

        show_trends = bool(getattr(self, "unified_show_trends", False))
        # Scroll the block list so the selected process is always on screen.
        available = max(3, height - len(header) - 4 - (4 if show_trends else 0))
        start = min(selected_process, len(blocks) - 1)
        used = len(blocks[start])
        while start > 0 and used + len(blocks[start - 1]) <= available:
            start -= 1
            used += len(blocks[start])

        end = start
        used = 0
        for index in range(start, len(blocks)):
            if used + len(blocks[index]) > available and index > start:
                break
            used += len(blocks[index])
            end = index

        header.append(
            f"Processes: {start + 1}-{end + 1}/{len(processes)} | "
            f"selected {selected_process + 1}"[:width]
        )

        lines = list(header)
        body_targets = {}
        for index in range(start, end + 1):
            for offset in range(len(blocks[index])):
                body_targets[len(lines) + offset] = ("process", index)
            lines.extend(blocks[index])

        self._body_click_targets = {0: ("back", None), **body_targets}
        if show_trends:
            lines.append(self._format_unified_gpu_trends(row))
        return lines

    def _render_unified_gpu_lines(self, raw_stats_by_client, last_update_time):
        """Render the unified TUI body from cached per-node GPU data."""
        if last_update_time is None:
            return ["Unified GPU table", "Loading GPU data..."]

        source_table = self._build_unified_gpu_table(raw_stats_by_client)
        if source_table.empty:
            node_count = 0
        else:
            node_count = len(
                source_table[["Node", "Hostname"]].drop_duplicates()
            )
        detailed = getattr(self, "unified_detailed", False)
        filter_mode = self._get_unified_filter_mode()
        filtered_table = self._filter_unified_gpu_table(source_table)
        sorted_table = self._sort_unified_gpu_table(filtered_table)
        table, selected_row, page_status = self._paginate_unified_gpu_table(
            sorted_table,
            detailed=detailed,
        )
        title = "Unified GPU table (Detailed)" if detailed else "Unified GPU table"
        section_headers = self._unified_section_headers(table, sorted_table)
        row_line_map = {}
        if filter_mode == "errors":
            rendered_table = "Error filter: GPU rows hidden"
        elif table.empty and not source_table.empty:
            filter_label = self.UNIFIED_FILTER_LABELS[filter_mode]
            rendered_table = f"No GPUs match the {filter_label} filter"
        elif detailed:
            rendered_table = self._format_unified_detailed_table(
                table,
                selected_row=selected_row,
                section_headers=section_headers,
                row_line_map=row_line_map,
            )
        else:
            display_table = table.copy()
            if not display_table.empty:
                display_table.insert(
                    0,
                    "sel",
                    [
                        ">" if index == selected_row else " "
                        for index in range(len(display_table))
                    ],
                )
                if section_headers:
                    # Node identity already lives in the band above each block.
                    display_table = display_table.drop(
                        columns=["Node", "Hostname"],
                        errors="ignore",
                    )
            rendered_table = self._format_fixed_width_table(
                display_table,
                border=True,
                column_labels=self.UNIFIED_TABLE_LABELS,
                fixed_width_columns=("sel",),
                section_headers=section_headers,
                row_line_map=row_line_map,
            )
        selected_gpu_row = (
            table.iloc[selected_row]
            if selected_row is not None and not table.empty
            else None
        )
        page_suffix = f" | {page_status}" if page_status else ""
        gpu_count_display = str(len(source_table))
        if filter_mode != "all":
            gpu_count_display = f"{len(filtered_table)}/{len(source_table)}"
        lines = [
            f"{title} | GPUs: {gpu_count_display} | "
            f"Nodes with GPU: {node_count}/{len(self.pool)}{page_suffix}",
            self._format_unified_capacity_summary(source_table),
        ]
        # The filter is restored from config.yml, so say it out loud whenever it
        # is the reason a GPU is missing from the table.
        hidden_by_filter = len(source_table) - len(filtered_table)
        if filter_mode != "all" and hidden_by_filter > 0:
            filter_label = self.UNIFIED_FILTER_LABELS[filter_mode]
            lines.append(
                colored(
                    f"Filter {filter_label}: {hidden_by_filter} of "
                    f"{len(source_table)} GPUs hidden ([f] to change)",
                    "yellow",
                    attrs=["bold"],
                )
            )
        # Remember where each GPU row landed so a click can select it.
        table_offset = self._screen_line_count(lines)
        page_start = int(getattr(self, "_unified_page_start", 0) or 0)
        self._body_click_targets = {
            table_offset + line_index: ("gpu", page_start + row_index)
            for line_index, row_index in row_line_map.items()
        }
        lines.append(rendered_table)
        status_lines = self._get_unified_node_status_lines(
            raw_stats_by_client,
            last_update_time,
            errors_only=(filter_mode == "errors"),
        )
        if filter_mode == "errors" and not status_lines:
            status_lines = ["No node errors"]
        if status_lines:
            lines.append("Node status:")
            lines.extend(status_lines)
        if (
            getattr(self, "unified_show_processes", False)
            and filter_mode != "errors"
        ):
            lines.append(
                self._format_unified_process_details(
                    raw_stats_by_client,
                    selected_gpu_row,
                )
            )
        if (
            getattr(self, "unified_show_trends", False)
            and filter_mode != "errors"
        ):
            lines.append(
                self._format_unified_gpu_trends(selected_gpu_row)
            )
        return lines

    def _write_tui_lines(self, output_lines):
        """Write one complete TUI frame to reduce visible flicker."""
        screen = (
            self.term.home
            + "\n".join(self.term.clear_eol + line for line in output_lines)
            + "\n"
            + self.term.clear_eos
        )
        sys.stdout.write(screen)
        sys.stdout.flush()

    def _format_error_panel(self, message: str, error_type: Optional[str] = None) -> str:
        try:
            width = os.get_terminal_size().columns
        except OSError:
            width = 80

        if error_type == "auth" and str(message).strip() == "Password incorrect":
            title = "Password incorrect"
        elif error_type == "auth":
            title = "Authentication failed"
        else:
            title = "Error"
        line1 = f" {title} ".center(width, " ")
        line2 = f" {message} ".center(width, " ")
        line3 = " ".center(width, " ")
        return "\n".join(
            [
                colored(line1[:width], "white", "on_red", attrs=["bold"]),
                colored(line2[:width], "white", "on_red", attrs=["bold"]),
                colored(line3[:width], "white", "on_red", attrs=["bold"]),
            ]
        )
    
    @staticmethod
    def _format_section_band(label, detail, width):
        """Render a node band: bold label, plain stats, dim rule to full width.

        Deliberately background-free; a full-width color block reads as an alert
        rather than a section divider.
        """
        if width <= 0:
            return ""
        label = str(label)
        detail = str(detail)
        separator = " -- "

        if len(label) >= width:
            label = label[: width - 2] + ".." if width > 2 else label[:width]
            separator = ""
            detail = ""
        elif len(label) + len(separator) + len(detail) > width:
            room = width - len(label) - len(separator)
            if room <= 3:
                separator = ""
                detail = ""
            else:
                detail = detail[: room - 2] + ".."

        pieces = [colored(label, "cyan", attrs=["bold"])]
        if separator:
            pieces.append(colored(separator, attrs=["dark"]))
        if detail:
            pieces.append(detail)
        tail = width - len(label) - len(separator) - len(detail)
        if tail == 1:
            pieces.append(" ")
        elif tail > 1:
            pieces.append(" " + colored("-" * (tail - 1), attrs=["dark"]))
        return "".join(pieces)

    def _format_fixed_width_table(
        self,
        df,
        border: bool = False,
        column_labels=None,
        *,
        min_width_overrides=None,
        importance_overrides=None,
        must_keep_columns=None,
        left_align_columns=None,
        fill_columns=None,
        fixed_width_columns=(),
        section_headers=None,
        row_line_map=None,
    ):
        """Format fixed-width table display.

        Optional keyword arguments let callers reuse the layout engine for
        non-GPU tables: column minimum widths, drop priority, columns that must
        survive on narrow terminals, left-aligned and space-absorbing columns,
        plus `section_headers` (row index -> banner text) for grouped views.
        `row_line_map` is filled in with line offset -> data row index so callers
        can turn a mouse click into a row.
        """
        if df.empty:
            return "No GPU data available"

        column_labels = column_labels or {}
        section_headers = section_headers or {}
        left_align_columns = set(left_align_columns or ()) | {"Node", "Hostname"}
        fixed_width_columns = set(fixed_width_columns or ())

        # Get terminal width
        try:
            terminal_width = os.get_terminal_size().columns
        except OSError:
            terminal_width = 120  # Default width
        
        # Define minimum width for each column
        min_widths = {
            'Node': 12,
            'Hostname': 15,
            'GPU': 4,
            'name': 12,
            'temp': 8,
            'fan': 8,
            'util': 8,
            'mem_util': 8,
            'rx': 10,
            'tx': 10,
            'power': 18,
            'memory[used/total]': 16,
            'processes': 20  # Add width for processes column
        }

        all_columns = list(df.columns)
        # "sel" is the selection marker column; it only exists in the unified table,
        # which may drop Node/Hostname when rows are grouped into node blocks.
        is_unified_table = any(
            column in all_columns for column in ("Node", "Hostname", "sel")
        )
        if is_unified_table:
            min_widths.update(
                {
                    "sel": 1,
                    "Node": 10,
                    "Hostname": 13,
                    "GPU": 3,
                    "name": 10,
                    "util": 7,
                    "memory[used/total]": 13,
                    "temp": 6,
                    "power": 12,
                    "processes": 14,
                }
            )
        min_widths.update(min_width_overrides or {})

        # Calculate widths based on terminal space
        separator_width = 3
        outer_width = 4 if border else 0  # "| " + " |"
        max_content_width = max(0, terminal_width - outer_width)

        # Column importance: larger => dropped earlier when narrow
        importance = {
            "sel": -1,
            "Node": 0,
            "Hostname": 1,
            "GPU": 2,
            "util": 3,
            "memory[used/total]": 4,
            "name": 5,
            "processes": 6,
            "mem_util": 7,
            "temp": 8,
            "power": 9,
            "rx": 10,
            "tx": 11,
            "fan": 12,
        }
        importance.update(importance_overrides or {})
        if must_keep_columns is not None:
            must_keep_names = tuple(must_keep_columns)
        elif is_unified_table:
            must_keep_names = (
                "sel",
                "Node",
                "Hostname",
                "GPU",
                "name",
                "util",
                "memory[used/total]",
            )
        else:
            must_keep_names = ("GPU", "util", "mem_util")
        must_keep = [column for column in must_keep_names if column in all_columns]

        min_widths_for_cols = {}
        for col in all_columns:
            min_width = min_widths.get(col, 12)
            label = column_labels.get(col, col)
            min_widths_for_cols[col] = max(min_width, len(str(label)))

        def min_table_width(cols) -> int:
            if not cols:
                return 0
            return sum(min_widths_for_cols[c] for c in cols) + separator_width * (len(cols) - 1)

        # Drop least important columns until it fits the terminal width
        selected_columns = list(all_columns)
        while selected_columns and min_table_width(selected_columns) > max_content_width:
            droppable = [c for c in selected_columns if c not in must_keep]
            if not droppable:
                droppable = list(selected_columns)
            drop_col = max(
                droppable,
                key=lambda c: (importance.get(c, 100), selected_columns.index(c)),
            )
            selected_columns.remove(drop_col)

        if not selected_columns:
            selected_columns = all_columns[:1]

        df_display = df[selected_columns]

        # Compute content width for each column
        content_widths = {}
        for col in selected_columns:
            max_len = len(str(col))
            for value in df_display[col]:
                value_len = len(str(value))
                if value_len > max_len:
                    max_len = value_len
            content_widths[col] = max_len

        desired_widths = {}
        min_widths_selected = {}
        for col in selected_columns:
            min_width = min_widths_for_cols.get(col, 12)
            min_widths_selected[col] = min_width
            desired_widths[col] = max(min_width, content_widths.get(col, min_width))

        total_separator_width = separator_width * (len(selected_columns) - 1)
        available_width = max_content_width - total_separator_width  # available for column contents
        if available_width < 1:
            available_width = 1

        min_total = sum(min_widths_selected.values())
        desired_total = sum(desired_widths.values())

        fill_priority = [
            "processes",
            "name",
            "Hostname",
            "Node",
            "power",
            "memory[used/total]",
            "rx",
            "tx",
            "temp",
            "fan",
            "util",
            "mem_util",
            "GPU",
        ]
        if fill_columns:
            fill_priority = list(fill_columns) + [
                col for col in fill_priority if col not in fill_columns
            ]

        if available_width >= desired_total:
            column_widths = dict(desired_widths)
            extra = available_width - desired_total
            if extra > 0 and not self.compact:
                if fill_columns:
                    spread_columns = [c for c in fill_columns if c in selected_columns]
                else:
                    spread_columns = [
                        c for c in selected_columns if c not in fixed_width_columns
                    ]
                if not spread_columns:
                    spread_columns = list(selected_columns)
                share, remainder = divmod(extra, len(spread_columns))
                if share:
                    for col in spread_columns:
                        column_widths[col] += share
                if remainder:
                    offset = terminal_width % len(spread_columns)
                    for i in range(remainder):
                        column_widths[spread_columns[(offset + i) % len(spread_columns)]] += 1
        elif available_width >= min_total:
            column_widths = dict(min_widths_selected)
            extra = available_width - min_total
            for col in (c for c in fill_priority if c in selected_columns):
                if extra <= 0:
                    break
                need = desired_widths[col] - column_widths[col]
                if need > 0:
                    add = min(extra, need)
                    column_widths[col] += add
                    extra -= add
        else:
            # Extremely narrow terminal: shrink columns below minimums, but keep at least 1 char
            column_widths = dict(min_widths_selected)
            excess = sum(column_widths.values()) - available_width
            if excess > 0:
                shrink_order = sorted(
                    selected_columns,
                    key=lambda c: (importance.get(c, 100), selected_columns.index(c)),
                    reverse=True,
                )
                for col in shrink_order:
                    if excess <= 0:
                        break
                    reducible = column_widths[col] - 1
                    if reducible <= 0:
                        continue
                    reduce_by = min(excess, reducible)
                    column_widths[col] -= reduce_by
                    excess -= reduce_by

        def truncate_text(text: str, width: int, tail_preserve: bool = False) -> str:
            if width <= 0:
                return ""
            if text is None:
                text = ""
            text = str(text)
            if len(text) <= width:
                return text
            if width <= 2:
                return text[:width]
            if tail_preserve:
                return ".." + text[-(width - 2):]
            return text[:width - 2] + ".."

        def parse_percent(value: str) -> Optional[float]:
            if value is None:
                return None
            value_str = str(value).strip()
            if not value_str or value_str in {"N/A", "-"}:
                return None
            numbers = extract_numbers(value_str)
            if not numbers:
                return None
            try:
                return float(numbers[0])
            except Exception:
                return None

        def parse_ratio_percent(value: str) -> Optional[float]:
            if value is None:
                return None
            value_str = str(value).strip()
            if not value_str or value_str in {"N/A", "-"} or "/" not in value_str:
                return None
            used_str, total_str = value_str.split("/", 1)
            try:
                used_numbers = extract_numbers(used_str)
                total_numbers = extract_numbers(total_str)
                if not used_numbers or not total_numbers:
                    return None
                used_val = float(used_numbers[0])
                total_val = float(total_numbers[0])
                if total_val <= 0:
                    return None
                return (used_val / total_val) * 100
            except Exception:
                return None

        def mem_bar_bg(percent: Optional[float]) -> Optional[str]:
            if percent is None:
                return None
            if percent >= 60:
                return "on_red"
            if percent >= 10:
                return "on_yellow"
            if percent > 0:
                return "on_green"
            return None

        def format_bar_cell(text: str, percent: Optional[float], width: int) -> str:
            if width <= 0:
                return ""
            text = truncate_text(text, width)

            chars = [" "] * width
            start = max(0, (width - len(text)) // 2)
            for i, ch in enumerate(text):
                pos = start + i
                if 0 <= pos < width:
                    chars[pos] = ch

            if percent is None:
                return "".join(chars)

            try:
                p = max(0.0, min(100.0, float(percent)))
            except Exception:
                return "".join(chars)

            fill_len = int(round((p / 100.0) * width))
            if p > 0 and fill_len == 0:
                fill_len = 1
            fill_len = max(0, min(width, fill_len))

            # Keep the unfilled portion on the terminal default background.
            # `termcolor`'s "on_grey" maps to ANSI 40 (black), which looks wrong
            # on light/gray terminal themes.
            fill_bg = mem_bar_bg(p)

            left = "".join(chars[:fill_len])
            right = "".join(chars[fill_len:])
            if fill_len > 0 and fill_bg:
                # Pair the bar background with a contrasting foreground; without a
                # foreground, the terminal's default (usually white/light) text
                # sits on a bright yellow/green bar and becomes unreadable. Only the
                # filled portion is recolored, so text over the unfilled region keeps
                # the terminal default color.
                bar_fg = {"on_red": "white", "on_yellow": "black", "on_green": "black"}.get(fill_bg)
                left = colored(left, bar_fg, on_color=fill_bg)
            return left + right

        # Format table header
        header_parts = []
        for col in selected_columns:
            width = column_widths.get(col, 12)
            col_name = truncate_text(str(column_labels.get(col, col)), width)
            header_parts.append(f"{col_name:^{width}}")
        header = " | ".join(header_parts)

        # Format separator line
        separator_parts = []
        for col in selected_columns:
            width = column_widths.get(col, 12)
            separator_parts.append("-" * width)
        separator = "-+-".join(separator_parts)

        # Format data rows
        inner_width = len(header)
        data_lines = []
        row_lines = {}
        for row_index, (_, row) in enumerate(df_display.iterrows()):
            band = section_headers.get(row_index)
            if band:
                data_lines.append(self._format_section_band(*band, inner_width))
            row_lines[len(data_lines)] = row_index
            row_parts = []
            row_util = str(row.get("util", "0"))
            row_util_color = get_utilization_color(row_util)
            for col in selected_columns:
                width = column_widths.get(col, 12)
                raw_value = row.get(col, "")
                value = truncate_text(
                    raw_value,
                    width,
                    tail_preserve=(col == "name" and not is_unified_table),
                )

                if col in left_align_columns:
                    row_parts.append(f"{value:<{width}}")
                    continue

                if col == "GPU":
                    cell = f"{value:^{width}}"
                    if row_util_color:
                        cell = colored(cell, row_util_color, attrs=["bold"])
                    row_parts.append(cell)
                    continue

                if col == "util" and value != "N/A":
                    percent = parse_percent(raw_value)
                    display_text = str(raw_value).replace(" ", "")
                    if percent is not None:
                        display_text = f"{int(round(percent))}%"
                    row_parts.append(format_bar_cell(display_text, percent, width))
                    continue

                if col == "mem_util" and value != "N/A":
                    percent = parse_percent(raw_value)
                    display_text = str(raw_value).replace(" ", "")
                    if percent is not None:
                        display_text = f"{int(round(percent))}%"
                    row_parts.append(format_bar_cell(display_text, percent, width))
                    continue

                if col == "memory[used/total]" and value != "N/A":
                    percent = parse_ratio_percent(raw_value)
                    row_parts.append(format_bar_cell(value, percent, width))
                    continue

                # Center-align all other columns
                row_parts.append(f"{value:^{width}}")

            data_lines.append(" | ".join(row_parts))

        result_lines = [header, separator] + data_lines
        data_offset = 2
        if border:
            top = "+" + "-" * (inner_width + 2) + "+"
            middle = "+-" + separator + "-+"
            result_lines = (
                [top, f"| {header} |", middle]
                + [f"| {line} |" for line in data_lines]
                + [top]
            )
            data_offset = 3

        if row_line_map is not None:
            for line_index, row_index in row_lines.items():
                row_line_map[data_offset + line_index] = row_index

        return "\n".join(result_lines)
    
    def _get_server_summary(self, stats, system_info):
        """Generate compact summary for collapsed server view."""
        summary_data = self._get_server_summary_data(stats, system_info)
        return self._format_server_summary(summary_data)

    def _get_server_summary_data(self, stats, system_info=None):
        """Compute summary data for formatting/alignment."""
        # Extract system stats from system_info if available
        sys_stats = {}
        data_source = None
        if system_info and isinstance(system_info, dict):
            data_source = system_info.get("data_source")
        if system_info and isinstance(system_info, dict):
            sys_stats = system_info.get("system_stats", {})

        if stats.empty:
            # Return system stats even when no GPU data
            return {
                "gpu_count": 0,
                "idle_count": 0,
                "avg_util": 0,
                "util_color": None,
                "mem_display": "N/A",
                "no_gpu": True,
                # System stats
                "cpu_cores": sys_stats.get("cpu_cores", 0),
                "cpu_percent": sys_stats.get("cpu_percent", 0.0),
                "mem_used_gb": sys_stats.get("mem_used_gb", 0.0),
                "mem_total_gb": sys_stats.get("mem_total_gb", 0.0),
                "swap_used_gb": sys_stats.get("swap_used_gb", 0.0),
                "swap_total_gb": sys_stats.get("swap_total_gb", 0.0),
                "data_source": data_source,
            }

        def mem_to_mib(value_str) -> int:
            if not value_str or str(value_str).strip() in {"N/A", ""}:
                return 0
            try:
                numbers = extract_numbers(str(value_str))
                if not numbers:
                    return 0
                value = float(numbers[0])
                unit = units_from_str(str(value_str)).lower()
                if unit in {"mib", "mb"}:
                    return int(value)
                if unit in {"gib", "gb"}:
                    return int(value * 1024)
                if unit in {"kib", "kb"}:
                    return int(value / 1024)
                if unit in {"b"}:
                    return int(value / (1024 * 1024))
                return int(value)
            except Exception:
                return 0

        gpu_count = len(stats)
        idle_count = 0
        total_util = 0
        total_mem_used_mib = 0
        total_mem_total_mib = 0

        for _, row in stats.iterrows():
            util_str = str(row.get("util", row.get("gpu_util", "0")))
            try:
                util_val = int(util_str.replace("%", "").strip())
                total_util += util_val
                if util_val < 5:
                    idle_count += 1
            except (ValueError, AttributeError):
                pass

            # Prefer explicit used/total fields (from nvidia-smi -q -x); fallback to pre-formatted column
            used_mib = mem_to_mib(row.get("used", ""))
            total_mib = mem_to_mib(row.get("total", ""))

            if used_mib == 0 and total_mib == 0:
                mem_col = row.get("memory[used/total]", "")
                if mem_col and "/" in str(mem_col):
                    try:
                        used_str, total_str = str(mem_col).split("/", 1)
                        used_mib = int("".join(filter(str.isdigit, used_str)) or 0)
                        total_mib = int("".join(filter(str.isdigit, total_str)) or 0)
                    except Exception:
                        used_mib = 0
                        total_mib = 0

            total_mem_used_mib += used_mib
            total_mem_total_mib += total_mib

        avg_util = total_util // gpu_count if gpu_count > 0 else 0

        if total_mem_total_mib > 0:
            if total_mem_total_mib >= 1024:
                mem_display = f"{round(total_mem_used_mib/1024)}GB/{round(total_mem_total_mib/1024)}GB"
            else:
                mem_display = f"{total_mem_used_mib}MB/{total_mem_total_mib}MB"
        else:
            mem_display = "N/A"

        if avg_util >= 80:
            util_color = "red"
        elif avg_util >= 50:
            util_color = "yellow"
        else:
            util_color = "green"

        return {
            "gpu_count": gpu_count,
            "idle_count": idle_count,
            "avg_util": avg_util,
            "util_color": util_color,
            "mem_display": mem_display,
            # System stats
            "cpu_cores": sys_stats.get("cpu_cores", 0),
            "cpu_percent": sys_stats.get("cpu_percent", 0.0),
            "mem_used_gb": sys_stats.get("mem_used_gb", 0.0),
            "mem_total_gb": sys_stats.get("mem_total_gb", 0.0),
            "swap_used_gb": sys_stats.get("swap_used_gb", 0.0),
            "swap_total_gb": sys_stats.get("swap_total_gb", 0.0),
            "data_source": data_source,
        }

    def _format_server_summary(self, summary_data, widths=None) -> str:
        """Format summary string; if widths provided, columns are aligned."""
        if not summary_data:
            return "No GPU data available"
        if isinstance(summary_data, dict) and summary_data.get("status") == "loading":
            return "Loading..."
        if isinstance(summary_data, dict) and summary_data.get("status") == "error":
            message = summary_data.get("message", "Error")
            error_type = summary_data.get("error_type")
            if error_type == "auth" and str(message).strip() == "Password incorrect":
                return colored("Password incorrect", "red", attrs=["bold"])
            return colored(message, "red", attrs=["bold"])
        if isinstance(summary_data, dict) and summary_data.get("status") == "empty":
            return "No GPU data available"

        gpu_count = summary_data["gpu_count"]
        idle_count = summary_data["idle_count"]
        avg_util = summary_data["avg_util"]
        util_color = summary_data["util_color"]
        mem_display = summary_data["mem_display"]
        no_gpu = summary_data.get("no_gpu", False)

        # System stats
        cpu_cores = summary_data.get("cpu_cores", 0)
        cpu_percent = summary_data.get("cpu_percent", 0.0)
        mem_used_gb = summary_data.get("mem_used_gb", 0.0)
        mem_total_gb = summary_data.get("mem_total_gb", 0.0)
        swap_used_gb = summary_data.get("swap_used_gb", 0.0)
        swap_total_gb = summary_data.get("swap_total_gb", 0.0)

        # Format system stats parts
        # CPU: utilization first, cores in brackets
        if cpu_cores > 0:
            cpu_percent_int = int(round(cpu_percent))
            if cpu_percent_int >= 80:
                cpu_color = "red"
            elif cpu_percent_int >= 50:
                cpu_color = "yellow"
            else:
                cpu_color = "green"
            cpu_util_str = colored(f"{cpu_percent_int:>3}%", cpu_color)
            cpu_part = f"CPU: {cpu_util_str}({cpu_cores}C)"
        else:
            cpu_part = ""

        # Memory: used/total with swap in brackets
        if mem_total_gb > 0:
            if swap_total_gb > 0:
                mem_sys_part = f"Mem: {mem_used_gb:.0f}/{mem_total_gb:.0f}G(Swap:{swap_used_gb:.1f}/{swap_total_gb:.0f}G)"
            else:
                mem_sys_part = f"Mem: {mem_used_gb:.0f}/{mem_total_gb:.0f}G"
        else:
            mem_sys_part = ""

        # Handle no GPU case - only show system stats
        if no_gpu:
            source = summary_data.get("data_source") or "unknown"
            label = "Unsupported" if source == "unsupported" else "No GPU"
            sys_parts = [p for p in [cpu_part, mem_sys_part] if p]
            if sys_parts:
                return f"{label} | src:{source} | " + " | ".join(sys_parts)
            return f"{label} | src:{source}"

        if widths:
            gpu_digits = widths.get("gpu_digits", len(str(gpu_count)))
            idle_digits = widths.get("idle_digits", len(str(idle_count)))
            util_digits = widths.get("util_digits", len(str(avg_util)))
            mem_width = widths.get("mem_width", len(str(mem_display)))
            cpu_cores_digits = widths.get("cpu_cores_digits", len(str(cpu_cores)))
        else:
            gpu_digits = len(str(gpu_count))
            idle_digits = len(str(idle_count))
            util_digits = len(str(avg_util))
            mem_width = len(str(mem_display))
            cpu_cores_digits = len(str(cpu_cores))

        gpu_part = f"{gpu_count:>{gpu_digits}} GPUs"
        idle_part = f"{idle_count:>{idle_digits}} idle"
        util_plain = f"{avg_util:>{util_digits}}%"
        util_part = colored(util_plain, util_color) if util_color else util_plain
        mem_part = f"{str(mem_display):>{mem_width}}"

        # Build the summary string
        parts = [f"{gpu_part} | {idle_part} | {util_part} avg | {mem_part}"]
        sys_parts = [p for p in [cpu_part, mem_sys_part] if p]
        if sys_parts:
            parts.append(" | ".join(sys_parts))

        source = summary_data.get("data_source")
        if source:
            parts.append(f"src:{source}")

        return " | ".join(parts)

    def _format_user_memory_totals(self, user_summary: dict, *, max_users: int = 10) -> str:
        """Format per-user total VRAM usage (MiB) as a compact single-line string."""
        if not user_summary:
            return ""

        items = []
        for user, mib in user_summary.items():
            try:
                mib_int = int(mib)
            except Exception:
                continue
            if mib_int <= 0:
                continue
            items.append((str(user), mib_int))

        if not items:
            return ""

        items.sort(key=lambda x: x[1], reverse=True)
        parts = []
        for user, mib_int in items[:max_users]:
            if mib_int >= 1024:
                parts.append(f"{user}({mib_int/1024:.1f}G)")
            else:
                parts.append(f"{user}({mib_int}M)")

        remaining = len(items) - max_users
        if remaining > 0:
            parts.append(f"+{remaining} more")
        return " ".join(parts)
    
    def print_stats(self, use_cache=False):
        """Print GPU stats with collapsible server view."""
        # Fetch new data or use cache
        if use_cache:
            with self._cache_lock:
                stats_list = self.cached_stats
                raw_stats_by_client = self.cached_raw_stats
                last_update_time = self._last_update_time
                last_fetch_duration = self._last_fetch_duration
                last_fetch_error = self._last_fetch_error
        else:
            fetch_started_at = time.time()
            try:
                stats_list, raw_stats_by_client = self.get_client_gpus_info(return_raw=True)
                fetch_error = None
            except Exception as e:
                stats_list, raw_stats_by_client = None, {}
                fetch_error = e
            fetch_duration = time.time() - fetch_started_at

            if stats_list is not None:
                self._record_unified_gpu_history(raw_stats_by_client)
            with self._cache_lock:
                if stats_list is not None:
                    self.cached_stats = stats_list
                    self.cached_raw_stats = raw_stats_by_client
                    self._last_update_time = time.time()
                    self._last_fetch_error = None
                else:
                    self._last_fetch_error = fetch_error
                self._last_fetch_duration = fetch_duration

            last_update_time = self._last_update_time
            last_fetch_duration = self._last_fetch_duration
            last_fetch_error = self._last_fetch_error

        if stats_list is None:
            stats_list = ["Loading..."] * len(self.pool)
        if not isinstance(raw_stats_by_client, dict):
            raw_stats_by_client = {}

        self._apply_default_expansion(raw_stats_by_client, last_update_time)

        # Disable expand/collapse for servers with auth errors (e.g., password incorrect)
        try:
            disabled = set()
            for idx in range(len(self.pool)):
                _stats, system_info = raw_stats_by_client.get(idx, (pd.DataFrame(), {}))
                if isinstance(system_info, dict) and system_info.get("error_type") == "auth":
                    disabled.add(idx)
            self._toggle_disabled_servers = disabled
        except Exception:
            self._toggle_disabled_servers = set()
        
        current_time = time.strftime("%H:%M:%S")
        
        # Ensure selected_server is within bounds
        if self.selected_server >= len(self.pool):
            self.selected_server = len(self.pool) - 1
        if self.selected_server < 0:
            self.selected_server = 0

        update_display = "--:--:--"
        if last_update_time:
            update_display = time.strftime("%H:%M:%S", time.localtime(last_update_time))
        fetch_display = ""
        if isinstance(last_fetch_duration, (int, float)):
            fetch_display = f" ({last_fetch_duration:.1f}s)"
        warn_display = " | WARN: refresh failed" if last_fetch_error else ""

        output_lines = []
        server_count = len(self.pool)
        server_label = "Server" if server_count == 1 else "Servers"
        try:
            terminal_width = os.get_terminal_size().columns
        except OSError:
            terminal_width = 80

        display_mode = getattr(self, "display_mode", self.DISPLAY_MODE_NODES)
        focused = display_mode == self.DISPLAY_MODE_UNIFIED and getattr(
            self, "unified_focus", False
        )
        if focused:
            view_label = "Unified/GPU focus"
            controls = (
                "[<-/h]Back [j/k]Process [click]Select [t]Trend [q] "
                "| click the title line to go back"
            )
            if len(controls) > terminal_width:
                controls = controls[: max(0, terminal_width - 3)] + "..."
        elif display_mode == self.DISPLAY_MODE_UNIFIED:
            detailed = getattr(self, "unified_detailed", False)
            view_label = "Unified/Detailed" if detailed else "Unified/Single-line"
            detail_action = "Single-line" if detailed else "Detailed"
            sort_mode = self._get_unified_sort_mode()
            sort_label = {
                "node": "Node",
                "available": "Free",
                "utilization": "Util",
            }[sort_mode]
            filter_mode = self._get_unified_filter_mode()
            filter_label = self.UNIFIED_FILTER_LABELS[filter_mode]
            group_label = (
                "Group" if getattr(self, "unified_group_by_node", True) else "Flat"
            )
            unsupported_label = (
                "Show" if getattr(self, "hide_unsupported", True) else "Hide"
            )
            controls = (
                f"[v]N [d]{detail_action} [s]{sort_label} [f]{filter_label} "
                f"[g]{group_label} [u]{unsupported_label} "
                f"[j/k]GPU [Pg] [Enter]Proc [t]Trend [q]"
            )
            if len(controls) > terminal_width:
                controls = controls[: max(0, terminal_width - 3)] + "..."
        else:
            view_label = "Per-node"
            controls = "[v] Unified view  [j/k] Select  [Enter] Toggle  [a/c] Expand/Collapse  [q] Quit"
        output_lines.append(
            f"Time: {current_time} | Updated: {update_display}{fetch_display} | "
            f"{server_label}: {server_count} | View: {view_label}{warn_display}"
        )
        output_lines.append(controls)

        if self.compact:
            separator_width = min(80, terminal_width)
        else:
            separator_width = max(20, terminal_width)
        output_lines.append("-" * separator_width)

        meta = {}
        if isinstance(raw_stats_by_client, dict):
            meta = raw_stats_by_client.get("_nvidb", {}) or {}
        user_memory_by_client = meta.get("user_memory_by_client", {}) or {}
        global_user_memory = meta.get("user_memory_global", {}) or {}

        if global_user_memory:
            global_line = f"Users (all nodes): {self._format_user_memory_totals(global_user_memory, max_users=12)}"
            if self.term.length(global_line) > terminal_width:
                global_line = global_line[: max(0, terminal_width - 3)] + "..."
            output_lines.append(global_line)

        if display_mode == self.DISPLAY_MODE_UNIFIED:
            body_offset = self._screen_line_count(output_lines)
            if focused:
                body = self._render_unified_focus_lines(
                    raw_stats_by_client,
                    last_update_time,
                )
            else:
                body = self._render_unified_gpu_lines(
                    raw_stats_by_client,
                    last_update_time,
                )
            output_lines.extend(body)
            # Translate the body-relative hit boxes into absolute screen rows.
            self._click_targets = {
                body_offset + line: target
                for line, target in (getattr(self, "_body_click_targets", {}) or {}).items()
            }
            self._write_tui_lines(output_lines)
            return

        self._click_targets = {}
        self._body_click_targets = {}

        # Align the collapsed server list by padding headers to the same display width
        index_width = len(str(len(self.pool)))
        server_rows = []
        max_header_width = 0

        summary_rows = []
        for idx, (client, stats_info) in enumerate(zip(self.pool, stats_list)):
            is_selected = idx == self.selected_server
            is_expanded = idx in self.expanded_servers
            toggle_disabled = idx in self._toggle_disabled_servers

            # Use cached raw stats for summary
            stats, system_info = raw_stats_by_client.get(idx, (pd.DataFrame(), {}))

            # Build summary
            if isinstance(system_info, dict) and system_info.get("error"):
                summary_data = {
                    "status": "error",
                    "message": system_info.get("error", "Error"),
                    "error_type": system_info.get("error_type"),
                }
            elif last_update_time is None and stats.empty:
                summary_data = {"status": "loading"}
            else:
                summary_data = self._get_server_summary_data(stats, system_info) or {"status": "empty"}

            # Format the header line (index padded for consistent width)
            if toggle_disabled:
                expand_icon = "!"
            else:
                expand_icon = "v" if is_expanded else ">"
            selector = "*" if is_selected else " "
            header_plain = f"{selector} {expand_icon} [{idx + 1:{index_width}d}] {client.description}"

            header_width = self.term.length(header_plain)
            max_header_width = max(max_header_width, header_width)

            summary_rows.append(summary_data)
            server_rows.append((idx, is_selected, is_expanded, header_plain, summary_data, stats_info))

        non_empty_summaries = [s for s in summary_rows if isinstance(s, dict) and "gpu_count" in s]
        if non_empty_summaries:
            widths = {
                "gpu_digits": max(len(str(s["gpu_count"])) for s in non_empty_summaries),
                "idle_digits": max(len(str(s["idle_count"])) for s in non_empty_summaries),
                "util_digits": max(len(str(s["avg_util"])) for s in non_empty_summaries),
                "mem_width": max(len(str(s["mem_display"])) for s in non_empty_summaries),
                "cpu_cores_digits": max(len(str(s.get("cpu_cores", 0))) for s in non_empty_summaries),
            }
        else:
            widths = None

        for idx, is_selected, is_expanded, header_plain, summary_data, stats_info in server_rows:
            pad = max_header_width - self.term.length(header_plain)
            header_padded = header_plain + (" " * pad if pad > 0 else "")

            if is_selected:
                header_display = self.term.reverse + header_padded + self.term.normal
            else:
                header_display = header_padded

            # Header with summary on same line (summary aligned)
            summary = self._format_server_summary(summary_data, widths=widths)
            self._click_targets[self._screen_line_count(output_lines)] = ("server", idx)
            output_lines.append(f"{header_display}  {summary}")

            # If expanded, print the full stats table (already formatted from get_client_gpus_info)
            if is_expanded:
                output_lines.extend(str(stats_info).splitlines())
                if isinstance(user_memory_by_client, dict):
                    user_summary = user_memory_by_client.get(idx, {}) or {}
                else:
                    user_summary = {}
                if user_summary:
                    user_line = f"Users: {self._format_user_memory_totals(user_summary, max_users=12)}"
                    if self.term.length(user_line) > terminal_width:
                        user_line = user_line[: max(0, terminal_width - 3)] + "..."
                    output_lines.append(user_line)
                output_lines.append("")  # Add spacing after expanded server

        self._write_tui_lines(output_lines)

    def _request_ui_refresh(self):
        self.ui_only_refresh = True
        self.refresh_needed.set()

    def _current_view_settings(self):
        """Snapshot the layout state persisted between runs."""
        return {
            "mode": (
                "unified"
                if getattr(self, "display_mode", self.DISPLAY_MODE_NODES)
                == self.DISPLAY_MODE_UNIFIED
                else "nodes"
            ),
            "detailed": bool(getattr(self, "unified_detailed", False)),
            "sort": self._get_unified_sort_mode(),
            "filter": self._get_unified_filter_mode(),
            "processes": bool(getattr(self, "unified_show_processes", False)),
            "trends": bool(getattr(self, "unified_show_trends", False)),
            "group_by_node": bool(getattr(self, "unified_group_by_node", True)),
            "hide_unsupported": bool(getattr(self, "hide_unsupported", True)),
            "mouse": bool(getattr(self, "mouse_enabled", True)),
        }

    def _persist_view_settings(self):
        """Write the current layout to config.yml; never break the TUI on error."""
        if not getattr(self, "_persist_view_enabled", False):
            return
        try:
            nvidb_config.save_view_settings(self._current_view_settings())
        except Exception as error:
            logging.debug(msg=f"Failed to persist view settings: {error}")

    def _apply_view_change(self):
        self._request_ui_refresh()
        self._persist_view_settings()

    def _toggle_display_mode(self):
        current_mode = getattr(self, "display_mode", self.DISPLAY_MODE_NODES)
        if current_mode == self.DISPLAY_MODE_UNIFIED:
            self.display_mode = self.DISPLAY_MODE_NODES
        else:
            self.display_mode = self.DISPLAY_MODE_UNIFIED
        self._apply_view_change()

    def _cycle_unified_sort_mode(self):
        current_mode = self._get_unified_sort_mode()
        next_index = (
            self.UNIFIED_SORT_MODES.index(current_mode) + 1
        ) % len(self.UNIFIED_SORT_MODES)
        self.unified_sort_mode = self.UNIFIED_SORT_MODES[next_index]
        self.unified_selected_gpu = 0
        self._apply_view_change()

    def _cycle_unified_filter_mode(self):
        current_mode = self._get_unified_filter_mode()
        next_index = (
            self.UNIFIED_FILTER_MODES.index(current_mode) + 1
        ) % len(self.UNIFIED_FILTER_MODES)
        self.unified_filter_mode = self.UNIFIED_FILTER_MODES[next_index]
        self.unified_selected_gpu = 0
        self._apply_view_change()

    def _move_unified_selection(self, delta):
        gpu_count = max(0, int(getattr(self, "_unified_gpu_count", 0) or 0))
        if gpu_count == 0:
            return False
        current = int(getattr(self, "unified_selected_gpu", 0) or 0)
        selected = max(0, min(current + delta, gpu_count - 1))
        if selected == current:
            return False
        self.unified_selected_gpu = selected
        self._request_ui_refresh()
        return True

    def _move_focus_process_selection(self, delta):
        count = max(0, int(getattr(self, "_focus_process_count", 0) or 0))
        if count == 0:
            return False
        current = int(getattr(self, "focus_selected_process", 0) or 0)
        selected = max(0, min(current + delta, count - 1))
        if selected == current:
            return False
        self.focus_selected_process = selected
        self._request_ui_refresh()
        return True

    def _enter_gpu_focus(self):
        """Open the single-GPU drill-down for the current selection."""
        if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
            return False
        if max(0, int(getattr(self, "_unified_gpu_count", 0) or 0)) == 0:
            return False
        if getattr(self, "unified_focus", False):
            return False
        self.unified_focus = True
        self.focus_selected_process = 0
        self._request_ui_refresh()
        return True

    def _leave_gpu_focus(self):
        if not getattr(self, "unified_focus", False):
            return False
        self.unified_focus = False
        self._request_ui_refresh()
        return True

    def _toggle_server_expansion(self, index):
        if index in getattr(self, "_toggle_disabled_servers", set()):
            return False
        if index in self.expanded_servers:
            self.expanded_servers.discard(index)
        else:
            self.expanded_servers.add(index)
        self._expansion_touched = True
        self._request_ui_refresh()
        return True

    def _handle_mouse_event(self, event):
        """Apply one mouse event and report whether the frame changed."""
        if not getattr(self, "mouse_enabled", True):
            return False

        if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
            if event.is_wheel_up or event.is_wheel_down:
                delta = -1 if event.is_wheel_up else 1
                selected = max(
                    0,
                    min(self.selected_server + delta, len(self.pool) - 1),
                )
                if selected == self.selected_server:
                    return False
                self.selected_server = selected
                self._request_ui_refresh()
                return True
            if not event.is_left_press:
                return False
            target = (getattr(self, "_click_targets", {}) or {}).get(event.row - 1)
            if target is None or target[0] != "server":
                return False
            index = target[1]
            # First click selects the node; clicking it again expands/collapses.
            if index == self.selected_server:
                return self._toggle_server_expansion(index)
            self.selected_server = index
            self._request_ui_refresh()
            return True

        focused = bool(getattr(self, "unified_focus", False))
        if event.is_wheel_up:
            return (
                self._move_focus_process_selection(-1)
                if focused
                else self._move_unified_selection(-1)
            )
        if event.is_wheel_down:
            return (
                self._move_focus_process_selection(1)
                if focused
                else self._move_unified_selection(1)
            )
        if not event.is_left_press:
            return False

        target = (getattr(self, "_click_targets", {}) or {}).get(event.row - 1)
        if target is None:
            return False
        kind, value = target
        if kind == "back":
            return self._leave_gpu_focus()
        if kind == "process":
            if value == int(getattr(self, "focus_selected_process", 0) or 0):
                return False
            self.focus_selected_process = value
            self._request_ui_refresh()
            return True
        if kind == "gpu":
            # First click selects; clicking the selected GPU opens its detail view.
            if value == int(getattr(self, "unified_selected_gpu", 0) or 0):
                return self._enter_gpu_focus()
            self.unified_selected_gpu = value
            self._request_ui_refresh()
            return True
        return False

    def _handle_keypress(self, key):
        """Apply one TUI keypress and return whether it changed visible state."""
        key_name = key.name if hasattr(key, "name") and key.name else str(key)
        key_lower = str(key).lower()

        if key_lower == "q":
            self.quit_flag.set()
            return True

        # The GPU drill-down is modal: only navigation keys apply while it is up.
        if (
            getattr(self, "display_mode", self.DISPLAY_MODE_NODES) == self.DISPLAY_MODE_UNIFIED
            and getattr(self, "unified_focus", False)
        ):
            if key_name == "KEY_LEFT" or key_lower == "h":
                return self._leave_gpu_focus()
            if key_lower == "j" or key_name == "KEY_DOWN":
                return self._move_focus_process_selection(1)
            if key_lower == "k" or key_name == "KEY_UP":
                return self._move_focus_process_selection(-1)
            if key_name in {"KEY_NPAGE", "KEY_PAGEDOWN"}:
                return self._move_focus_process_selection(5)
            if key_name in {"KEY_PPAGE", "KEY_PAGEUP"}:
                return self._move_focus_process_selection(-5)
            if key_lower == "t":
                self.unified_show_trends = not getattr(
                    self,
                    "unified_show_trends",
                    False,
                )
                self._apply_view_change()
                return True
            return False

        if key_name == "KEY_RIGHT" or key_lower == "l":
            return self._enter_gpu_focus()
        if key_lower == "v":
            self._toggle_display_mode()
            return True
        if key_lower == "d":
            if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
                return False
            self.unified_detailed = not getattr(self, "unified_detailed", False)
            self._apply_view_change()
            return True
        if key_lower == "g":
            if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
                return False
            self.unified_group_by_node = not getattr(
                self,
                "unified_group_by_node",
                True,
            )
            self._apply_view_change()
            return True
        if key_lower == "u":
            if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
                return False
            self.hide_unsupported = not getattr(self, "hide_unsupported", True)
            self._apply_view_change()
            return True
        if key_lower == "s":
            if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
                return False
            self._cycle_unified_sort_mode()
            return True
        if key_lower == "f":
            if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
                return False
            self._cycle_unified_filter_mode()
            return True
        if key_lower == "t":
            if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) != self.DISPLAY_MODE_UNIFIED:
                return False
            if max(0, int(getattr(self, "_unified_gpu_count", 0) or 0)) == 0:
                return False
            self.unified_show_trends = not getattr(
                self,
                "unified_show_trends",
                False,
            )
            self._apply_view_change()
            return True
        if key_lower == "h":
            return False

        if getattr(self, "display_mode", self.DISPLAY_MODE_NODES) == self.DISPLAY_MODE_UNIFIED:
            if key_lower == "j" or key_name == "KEY_DOWN":
                return self._move_unified_selection(1)
            if key_lower == "k" or key_name == "KEY_UP":
                return self._move_unified_selection(-1)
            if key_name in {"KEY_NPAGE", "KEY_PAGEDOWN"}:
                return self._move_unified_selection(
                    max(1, int(getattr(self, "_unified_page_size", 1) or 1))
                )
            if key_name in {"KEY_PPAGE", "KEY_PAGEUP"}:
                return self._move_unified_selection(
                    -max(1, int(getattr(self, "_unified_page_size", 1) or 1))
                )
            if key_name == "KEY_ENTER" or key_lower == " " or key in {"\n", "\r"}:
                if max(0, int(getattr(self, "_unified_gpu_count", 0) or 0)) == 0:
                    return False
                self.unified_show_processes = not getattr(
                    self,
                    "unified_show_processes",
                    False,
                )
                self._apply_view_change()
                return True
            return False

        if key_lower == "j" or key_name == "KEY_DOWN":
            if self.selected_server < len(self.pool) - 1:
                self.selected_server += 1
                self._request_ui_refresh()
                return True
        elif key_lower == "k" or key_name == "KEY_UP":
            if self.selected_server > 0:
                self.selected_server -= 1
                self._request_ui_refresh()
                return True
        elif key_name == "KEY_ENTER" or key_lower == " " or key in {"\n", "\r"}:
            return self._toggle_server_expansion(self.selected_server)
        elif key_lower == "a":
            disabled = getattr(self, "_toggle_disabled_servers", set())
            self.expanded_servers = {
                index for index in range(len(self.pool)) if index not in disabled
            }
            self._expansion_touched = True
            self._request_ui_refresh()
            return True
        elif key_lower == "c":
            self.expanded_servers.clear()
            self._expansion_touched = True
            self._request_ui_refresh()
            return True
        return False

    def _keyboard_listener(self, cbreak_context):
        """Real-time keyboard listener thread, monitors keys for navigation and control."""
        parser = MouseSequenceParser()
        try:
            while not self.quit_flag.is_set():
                try:
                    key = self.term.inkey(timeout=0.1)
                    if not key:
                        # An escape that never became a mouse report is just Esc.
                        for pending in parser.flush():
                            self._handle_keypress(pending)
                        continue
                    events, keys = parser.feed(key)
                    for event in events:
                        self._handle_mouse_event(event)
                    for pending in keys:
                        self._handle_keypress(pending)
                except KeyboardInterrupt:
                    break
        except Exception:
            pass

    def _start_mouse_reporting(self):
        """Ask the terminal for SGR mouse reports, when the user wants them."""
        self._mouse_reporting = False
        if not getattr(self, "mouse_enabled", True):
            return
        try:
            if not sys.stdout.isatty():
                return
            sys.stdout.write(MOUSE_ENABLE_SEQUENCE)
            sys.stdout.flush()
            self._mouse_reporting = True
        except Exception as error:
            logging.debug(msg=f"Failed to enable mouse reporting: {error}")

    def _stop_mouse_reporting(self):
        """Always restore normal terminal selection behaviour on the way out."""
        if not getattr(self, "_mouse_reporting", False):
            return
        self._mouse_reporting = False
        try:
            sys.stdout.write(MOUSE_DISABLE_SEQUENCE)
            sys.stdout.flush()
        except Exception:
            pass

    def _background_refresh(self, interval_seconds: float = 1.0):
        """Background thread: fetch stats periodically so UI thread stays responsive."""
        while not self.quit_flag.is_set():
            fetch_started_at = time.time()
            try:
                stats_list, raw_stats_by_client = self.get_client_gpus_info(return_raw=True)
                fetch_error = None
            except Exception as e:
                stats_list, raw_stats_by_client = None, {}
                fetch_error = e
            fetch_duration = time.time() - fetch_started_at

            if stats_list is not None:
                self._record_unified_gpu_history(raw_stats_by_client)
            with self._cache_lock:
                if stats_list is not None:
                    self.cached_stats = stats_list
                    self.cached_raw_stats = raw_stats_by_client
                    self._last_update_time = time.time()
                    self._last_fetch_error = None
                else:
                    self._last_fetch_error = fetch_error
                self._last_fetch_duration = fetch_duration

            # Trigger UI refresh (both for new data and errors)
            self.refresh_needed.set()

            # Keep a minimum idle interval between refreshes to avoid hammering remote hosts
            sleep_seconds = max(0.0, interval_seconds)
            end_time = time.time() + sleep_seconds
            while time.time() < end_time and not self.quit_flag.is_set():
                time.sleep(0.1)
    
    def print_refresh(self):
        """Real-time GPU status display with global keyboard monitoring"""
        print("GPU monitoring starting...")
        print("Controls:")
        print("   j/k or Up/Down : Navigate between servers or unified GPUs")
        print("   PgUp/PgDn      : Change unified GPU page")
        print("   Enter/Space    : Toggle server or unified GPU details")
        print("   a              : Expand all")
        print("   c              : Collapse all")
        print("   v              : Switch unified/per-node view")
        print("   d              : Toggle unified single-line/detailed rows")
        print("   s              : Cycle unified sorting")
        print("   f              : Cycle unified GPU filters")
        print("   g              : Toggle unified per-node grouping")
        print("   u              : Show/hide nodes without GPU support")
        print("   t              : Toggle selected GPU trends")
        print("   Right/l        : Open the selected GPU (full process commands)")
        print("   Left/h         : Leave the GPU detail view")
        print("   Mouse          : Click a GPU to select, click again to open it")
        print("   q              : Quit")
        print("=" * 60)

        # Use cbreak context in main thread for proper cleanup on Ctrl+C
        cbreak_ctx = self.term.cbreak()
        cbreak_ctx.__enter__()
        self._start_mouse_reporting()

        try:
            # Start keyboard listener thread (uses cbreak mode from main thread)
            keyboard_thread = threading.Thread(target=self._keyboard_listener, args=(cbreak_ctx,), daemon=True)
            keyboard_thread.start()

            # Start background data refresh thread (prevents remote SSH calls from blocking UI)
            refresh_thread = threading.Thread(target=self._background_refresh, daemon=True)
            refresh_thread.start()
            
            with self.term.hidden_cursor():
                # Initial draw (may show "Loading..." until first background refresh completes)
                self.print_stats(use_cache=True)

                while not self.quit_flag.is_set():
                    # Event-driven redraw: avoids back-to-back full redraws (less flicker)
                    self.refresh_needed.wait(timeout=1.0)
                    self.refresh_needed.clear()
                    if self.quit_flag.is_set():
                        break
                    self.print_stats(use_cache=True)
                
        except KeyboardInterrupt:
            pass  # Silently exit on Ctrl+C
        except Exception as e:
            print(f"\n\n Error occurred: {e}")
        finally:
            self.quit_flag.set()  # Ensure thread exits
            self._stop_mouse_reporting()
            # Explicitly exit cbreak mode to restore terminal state
            try:
                cbreak_ctx.__exit__(None, None, None)
            except Exception:
                pass
            # Print newline to ensure clean prompt
            print()

    def print_once(self):
        """Print GPU stats once and exit (no TUI loop)"""
        current_time = time.strftime("%Y-%m-%d %H:%M:%S")
        server_count = len(self.pool)
        server_label = "Server" if server_count == 1 else "Servers"
        print(f"Time: {current_time} | {server_label}: {server_count}")
        try:
            terminal_width = os.get_terminal_size().columns
        except OSError:
            terminal_width = 80
        if self.compact:
            separator_width = min(80, terminal_width)
        else:
            separator_width = max(20, terminal_width)
        print("-" * separator_width)
        
        # Get stats
        stats_list, raw_stats_by_client = self.get_client_gpus_info(return_raw=True)

        meta = {}
        if isinstance(raw_stats_by_client, dict):
            meta = raw_stats_by_client.get("_nvidb", {}) or {}
        user_memory_by_client = meta.get("user_memory_by_client", {}) or {}
        global_user_memory = meta.get("user_memory_global", {}) or {}
        
        for idx, (client, stats_info) in enumerate(zip(self.pool, stats_list)):
            stats, system_info = raw_stats_by_client.get(idx, (pd.DataFrame(), {}))
            
            # Build summary
            summary = self._get_server_summary(stats, system_info)
            
            # Print header with summary
            print(f"[{idx + 1}] {client.description}  {summary}")
            
            # Print the full stats table
            print(stats_info)
            if isinstance(user_memory_by_client, dict):
                user_summary = user_memory_by_client.get(idx, {}) or {}
            else:
                user_summary = {}
            if user_summary:
                print(f"Users: {self._format_user_memory_totals(user_summary, max_users=12)}")
            print()  # Add spacing after each server

        if global_user_memory:
            print(f"Users (all nodes): {self._format_user_memory_totals(global_user_memory, max_users=12)}")
