"""
skills/threat_analyst/reputation_intel.py

Fetches reputation intelligence for IPs and domains from public APIs:
- AbuseIPDB: IP abuse history
- Talos: IP intelligence
- AlienVault OTX: Domain/IP threat data
- VirusTotal: File/URL/IP/Domain intelligence
- NetAPI: IP/domain compromised-feed lookup (no API key, opt-in with NETAPI_REPUTATION)
- MITRE ATT&CK: Vulnerability and technique data

Gracefully handles missing API keys and network failures.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Optional
from datetime import datetime

import requests

logger = logging.getLogger(__name__)

# API endpoints and configuration
ABUSEIPDB_URL = "https://api.abuseipdb.com/api/v2/check"
ABUSEIPDB_KEY = os.getenv("ABUSEIPDB_API_KEY", "")

ALIENVAULT_URL = "https://otx.alienvault.com/api/v1/indicators"
ALIENVAULT_KEY = os.getenv("ALIENVAULT_API_KEY", "")

VIRUSTOTAL_URL = "https://www.virustotal.com/api/v3"
VIRUSTOTAL_KEY = os.getenv("VIRUSTOTAL_API_KEY", "")

OTX_ENTITY_PATHS = {"ip": "IPv4", "domain": "domain"}
VIRUSTOTAL_ENTITY_PATHS = {"ip": "ip_addresses", "domain": "domains"}

NETAPI_URL = "https://netapi.com/api-json/"
# NetAPI needs no key. It is off by default because every lookup sends the
# IP or domain to an external service: set NETAPI_REPUTATION=true to enable.
NETAPI_ENABLED = os.getenv("NETAPI_REPUTATION", "")

TALOS_URL = "https://api.amp.cisco.com/v1"
TALOS_KEY = os.getenv("TALOS_CLIENT_ID", "")
TALOS_SECRET = os.getenv("TALOS_CLIENT_SECRET", "")

MITRE_URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack"

REQUEST_TIMEOUT = 5
MAX_RETRIES = 1


def _runtime_key(environment_name: str, configured_value: str) -> str:
    """Read credentials after .env reloads while preserving test overrides."""
    return configured_value or os.getenv(environment_name, "")


def _netapi_enabled() -> bool:
    """NetAPI lookups are keyless, so an explicit opt-in flag turns them on."""
    value = _runtime_key("NETAPI_REPUTATION", NETAPI_ENABLED)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def get_ip_reputation(ip: str) -> dict:
    """
    Fetch reputation scores for an IP from multiple sources.
    
    Returns dict with reputation data from available APIs:
    {
        "ip": "1.2.3.4",
        "abuseipdb": {"abuse_score": 75, "reports": 5, "last_reported": "2026-03-02"},
        "alienvault": {"pulses": 2, "reputation": "malicious", "tags": ["botnet", "c2"]},
        "talos": {"reputation": -50, "categories": ["spam", "malware"]},
        "virustotal": {"malicious": 5, "undetected": 60, "suspicious": 2},
        "netapi": {"listed_now": true, "listed_ever": true, "block_reason": "..."},
        "combined_risk": "HIGH"  # HIGH/MEDIUM/LOW based on multiple sources
    }
    """
    result = {
        "ip": ip,
        "queries": [],
        "combined_risk": "UNKNOWN",
    }

    # Validate IP format
    if not _is_valid_ip(ip):
        logger.warning(f"[reputation_intel] Invalid IP format: {ip}")
        return result

    # Try AbuseIPDB
    if _runtime_key("ABUSEIPDB_API_KEY", ABUSEIPDB_KEY):
        try:
            abuse_data = _query_abuseipdb(ip)
            if abuse_data:
                result["abuseipdb"] = abuse_data
                result["queries"].append("abuseipdb")
        except Exception as e:
            logger.debug(f"[reputation_intel] AbuseIPDB query failed for {ip}: {e}")

    # Try AlienVault OTX
    if _runtime_key("ALIENVAULT_API_KEY", ALIENVAULT_KEY):
        try:
            alien_data = _query_alienvault(ip, "ip")
            if alien_data:
                result["alienvault"] = alien_data
                result["queries"].append("alienvault")
        except Exception as e:
            logger.debug(f"[reputation_intel] AlienVault query failed for {ip}: {e}")

    # Try Talos
    if _runtime_key("TALOS_CLIENT_ID", TALOS_KEY) and _runtime_key("TALOS_CLIENT_SECRET", TALOS_SECRET):
        try:
            talos_data = _query_talos(ip)
            if talos_data:
                result["talos"] = talos_data
                result["queries"].append("talos")
        except Exception as e:
            logger.debug(f"[reputation_intel] Talos query failed for {ip}: {e}")

    # Try VirusTotal
    if _runtime_key("VIRUSTOTAL_API_KEY", VIRUSTOTAL_KEY):
        try:
            vt_data = _query_virustotal(ip, "ip")
            if vt_data:
                result["virustotal"] = vt_data
                result["queries"].append("virustotal")
        except Exception as e:
            logger.debug(f"[reputation_intel] VirusTotal query failed for {ip}: {e}")

    # Try NetAPI compromised feed (no key, opt-in)
    if _netapi_enabled():
        try:
            netapi_data = _query_netapi(ip)
            if netapi_data:
                result["netapi"] = netapi_data
                result["queries"].append("netapi")
        except Exception as e:
            logger.debug(f"[reputation_intel] NetAPI query failed for {ip}: {e}")

    # Calculate combined risk
    result["combined_risk"] = _calculate_combined_risk(result)

    return result


def get_domain_reputation(domain: str) -> dict:
    """
    Fetch reputation scores for a domain from multiple sources.
    
    Returns dict with reputation data from available APIs.
    """
    result = {
        "domain": domain,
        "queries": [],
        "combined_risk": "UNKNOWN",
    }

    # Validate domain format
    if not _is_valid_domain(domain):
        logger.warning(f"[reputation_intel] Invalid domain format: {domain}")
        return result

    # Try AlienVault OTX
    if _runtime_key("ALIENVAULT_API_KEY", ALIENVAULT_KEY):
        try:
            alien_data = _query_alienvault(domain, "domain")
            if alien_data:
                result["alienvault"] = alien_data
                result["queries"].append("alienvault")
        except Exception as e:
            logger.debug(f"[reputation_intel] AlienVault query failed for {domain}: {e}")

    # Try VirusTotal
    if _runtime_key("VIRUSTOTAL_API_KEY", VIRUSTOTAL_KEY):
        try:
            vt_data = _query_virustotal(domain, "domain")
            if vt_data:
                result["virustotal"] = vt_data
                result["queries"].append("virustotal")
        except Exception as e:
            logger.debug(f"[reputation_intel] VirusTotal query failed for {domain}: {e}")

    # Try NetAPI compromised feed (no key, opt-in)
    if _netapi_enabled():
        try:
            netapi_data = _query_netapi(domain)
            if netapi_data:
                result["netapi"] = netapi_data
                result["queries"].append("netapi")
        except Exception as e:
            logger.debug(f"[reputation_intel] NetAPI query failed for {domain}: {e}")

    # Calculate combined risk
    result["combined_risk"] = _calculate_combined_risk(result)

    return result


def get_mitre_data(tactic: str = None, technique: str = None) -> dict:
    """
    Fetch MITRE ATT&CK data for tactics and techniques.
    
    Returns dict with MITRE framework information.
    """
    result = {
        "framework": "MITRE ATT&CK",
        "data": {},
    }

    try:
        # This would require downloading and parsing MITRE CTI data
        # For now, return a placeholder that can be enhanced
        logger.debug("[reputation_intel] MITRE ATT&CK data fetch (not yet implemented)")
    except Exception as e:
        logger.debug(f"[reputation_intel] MITRE data fetch failed: {e}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Private API Query Functions
# ──────────────────────────────────────────────────────────────────────────────

def _query_abuseipdb(ip: str) -> dict:
    """Query AbuseIPDB API for IP reputation."""
    api_key = _runtime_key("ABUSEIPDB_API_KEY", ABUSEIPDB_KEY)
    if not api_key:
        return {}

    headers = {
        "Key": api_key,
        "Accept": "application/json",
    }
    params = {
        "ipAddress": ip,
        "maxAgeInDays": 90,
        "verbose": "",
    }

    try:
        resp = requests.get(
            ABUSEIPDB_URL,
            headers=headers,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        report = data.get("data", {})
        
        return {
            "abuse_score": report.get("abuseConfidenceScore", 0),
            "reports": report.get("totalReports", 0),
            "last_reported": report.get("lastReportedAt", "never"),
            "is_whitelisted": report.get("isWhitelisted", False),
            "usage_type": report.get("usageType", "unknown"),
        }
    except Exception as e:
        logger.debug(f"[reputation_intel] AbuseIPDB error: {e}")
        return {}


def _query_alienvault(entity: str, entity_type: str) -> dict:
    """Query AlienVault OTX API for entity reputation."""
    api_key = _runtime_key("ALIENVAULT_API_KEY", ALIENVAULT_KEY)
    if not api_key:
        return {}

    path_type = OTX_ENTITY_PATHS.get(entity_type)
    if not path_type:
        logger.debug("[reputation_intel] Unsupported AlienVault entity type: %s", entity_type)
        return {}
    url = f"{ALIENVAULT_URL}/{path_type}/{entity}/general"
    headers = {"X-OTX-API-KEY": api_key}

    try:
        resp = requests.get(
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        
        pulses = data.get("pulse_info", {}).get("pulses", [])
        tags = set()
        for pulse in pulses:
            tags.update(pulse.get("tags", []))
        
        reputation = "clean"
        if len(pulses) > 5:
            reputation = "malicious"
        elif len(pulses) > 2:
            reputation = "suspicious"
        
        return {
            "pulses": len(pulses),
            "reputation": reputation,
            "tags": list(tags)[:10],  # Top 10 tags
        }
    except Exception as e:
        logger.debug(f"[reputation_intel] AlienVault error: {e}")
        return {}


def _query_netapi(entity: str) -> dict:
    """Query the keyless NetAPI compromised-check lookup for an IP or domain."""
    try:
        resp = requests.get(
            NETAPI_URL,
            params={"method": "compromised-check", "value": entity},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or "listed_now" not in data:
            return {}

        return {
            "listed_now": bool(data.get("listed_now")),
            "listed_ever": bool(data.get("listed_ever")),
            "first_seen": data.get("first_seen"),
            "last_seen": data.get("last_seen"),
            "block_reason": data.get("block_reason"),
            "threat_type": data.get("threat_type"),
        }
    except Exception as e:
        logger.debug(f"[reputation_intel] NetAPI error: {e}")
        return {}


def _query_talos(ip: str) -> dict:
    """Query Cisco Talos API for IP reputation."""
    if not _runtime_key("TALOS_CLIENT_ID", TALOS_KEY) or not _runtime_key("TALOS_CLIENT_SECRET", TALOS_SECRET):
        return {}

    try:
        # Talos API requires OAuth - simplified version
        # Real implementation would need OAuth flow
        logger.debug("[reputation_intel] Talos query (OAuth not configured)")
        return {}
    except Exception as e:
        logger.debug(f"[reputation_intel] Talos error: {e}")
        return {}


def _query_virustotal(entity: str, entity_type: str) -> dict:
    """Query VirusTotal API for entity reputation."""
    api_key = _runtime_key("VIRUSTOTAL_API_KEY", VIRUSTOTAL_KEY)
    if not api_key:
        return {}

    headers = {"x-apikey": api_key}
    
    try:
        # VirusTotal v3 API endpoints
        path_type = VIRUSTOTAL_ENTITY_PATHS.get(entity_type)
        if not path_type:
            logger.debug("[reputation_intel] Unsupported VirusTotal entity type: %s", entity_type)
            return {}
        url = f"{VIRUSTOTAL_URL}/{path_type}/{entity}"
        resp = requests.get(
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        
        stats = data.get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
        
        return {
            "malicious": stats.get("malicious", 0),
            "suspicious": stats.get("suspicious", 0),
            "undetected": stats.get("undetected", 0),
            "harmless": stats.get("harmless", 0),
        }
    except Exception as e:
        logger.debug(f"[reputation_intel] VirusTotal error: {e}")
        return {}


# ──────────────────────────────────────────────────────────────────────────────
# Validation and Risk Calculation
# ──────────────────────────────────────────────────────────────────────────────

def _is_valid_ip(ip: str) -> bool:
    """Validate IPv4 address format."""
    pattern = r"^(?:\d{1,3}\.){3}\d{1,3}$"
    if not re.match(pattern, ip):
        return False
    parts = ip.split(".")
    return all(0 <= int(p) <= 255 for p in parts)


def _is_valid_domain(domain: str) -> bool:
    """Validate domain format."""
    pattern = r"^(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$"
    return bool(re.match(pattern, domain.lower()))


def _calculate_combined_risk(intel_result: dict) -> str:
    """Calculate combined risk level from multiple sources."""
    risk_score = 0
    
    # AbuseIPDB score (0-100)
    if "abuseipdb" in intel_result:
        abuse_score = intel_result["abuseipdb"].get("abuse_score", 0)
        if abuse_score > 75:
            risk_score += 40
        elif abuse_score > 50:
            risk_score += 25
        elif abuse_score > 25:
            risk_score += 10
    
    # AlienVault reputation
    if "alienvault" in intel_result:
        reputation = intel_result["alienvault"].get("reputation", "clean")
        if reputation == "malicious":
            risk_score += 40
        elif reputation == "suspicious":
            risk_score += 20
    
    # VirusTotal detection ratio
    if "virustotal" in intel_result:
        stats = intel_result["virustotal"]
        malicious = stats.get("malicious", 0)
        suspicious = stats.get("suspicious", 0)
        total = malicious + suspicious + stats.get("harmless", 0) + stats.get("undetected", 0)
        if total > 0:
            detection_ratio = (malicious + suspicious) / total
            if detection_ratio > 0.5:
                risk_score += 40
            elif detection_ratio > 0.2:
                risk_score += 20
    
    # NetAPI compromised feed: listed within the last 48 hours (IP) / current list (domain)
    if "netapi" in intel_result:
        if intel_result["netapi"].get("listed_now"):
            risk_score += 40

    # Determine risk level
    if risk_score >= 60:
        return "HIGH"
    elif risk_score >= 30:
        return "MEDIUM"
    else:
        return "LOW"
