"""RaspiWiFi configuration utilities for Raspberry Pi access point mode."""

import os

raspi_wifi_conf_file: str = "/etc/raspiwifi/raspiwifi.conf"


def get_raspi_wifi_conf_vals() -> tuple[str, str, str, str]:
    """Extract values from the RaspiWiFi configuration file.

    Reads the RaspiWiFi configuration and returns network settings.

    Returns:
        Tuple of (server_port, ssid_prefix, ssl_enabled, wpa_key).

    References:
        - https://github.com/jasbur/RaspiWiFi/blob/master/initial_setup.py
        - https://github.com/jasbur/RaspiWiFi/blob/master/libs/reset_device/static_files/raspiwifi.conf
    """
    # Define default values.
    server_port = "80"
    ssid_prefix = "RaspiWiFi Setup"
    ssl_enabled = "0"
    wpa_key = ""

    # Override the default values according to the configuration file.
    with open(raspi_wifi_conf_file, encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines:
        if "server_port=" in line:
            server_port = line.split("t=")[1].strip()
        elif "ssid_prefix=" in line:
            ssid_prefix = line.split("x=")[1].strip()
        elif "ssl_enabled=" in line:
            ssl_enabled = line.split("d=")[1].strip()
        elif "wpa_key=" in line:
            wpa_key = line.split("wpa_key=")[1].strip()

    return (server_port, ssid_prefix, ssl_enabled, wpa_key)


def get_raspi_wifi_text(url: str) -> list[str]:
    """Get display text for RaspiWiFi access point connection info.

    Args:
        url: The PiKaraoke URL to display for WiFi configuration.

    Returns:
        List of strings with WiFi network name and configuration URL.
    """
    ap_name = ""
    ap_password = ""

    if os.path.isfile(raspi_wifi_conf_file):
        conf_vals = get_raspi_wifi_conf_vals()
        ap_name = conf_vals[1]
        ap_password = conf_vals[3]

    if len(ap_password) > 0:
        text = [
            f"Wifi Network: {ap_name} Password: {ap_password}",
            f"Configure Wifi: {url.rpartition(':')[0]}",
        ]
    else:
        text = [f"Wifi Network: {ap_name}", f"Configure Wifi: {url.rpartition(':')[0]}"]

    return text
