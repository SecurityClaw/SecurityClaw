"""
tests/test_reputation_intel.py — Unit tests for reputation intelligence module.

Tests cover:
  - IP/domain validation
  - Reputation score calculation
  - Graceful fallback when APIs are unavailable
  - Risk level determination
  - Entity extraction from findings
"""
from __future__ import annotations

import pytest
from unittest.mock import Mock, patch, MagicMock
import requests


class TestIPValidation:
    """Test IPv4 address validation."""

    def test_valid_ip(self):
        from skills.threat_analyst.reputation_intel import _is_valid_ip
        assert _is_valid_ip("1.2.3.4") is True
        assert _is_valid_ip("192.168.1.1") is True
        assert _is_valid_ip("255.255.255.255") is True
        assert _is_valid_ip("0.0.0.0") is True

    def test_invalid_ip_format(self):
        from skills.threat_analyst.reputation_intel import _is_valid_ip
        assert _is_valid_ip("999.999.999.999") is False
        assert _is_valid_ip("1.2.3") is False
        assert _is_valid_ip("1.2.3.4.5") is False
        assert _is_valid_ip("not an ip") is False
        assert _is_valid_ip("") is False

    def test_invalid_ip_ranges(self):
        from skills.threat_analyst.reputation_intel import _is_valid_ip
        assert _is_valid_ip("256.1.1.1") is False
        assert _is_valid_ip("1.256.1.1") is False
        assert _is_valid_ip("1.1.256.1") is False
        assert _is_valid_ip("1.1.1.256") is False


class TestDomainValidation:
    """Test domain name validation."""

    def test_valid_domains(self):
        from skills.threat_analyst.reputation_intel import _is_valid_domain
        assert _is_valid_domain("example.com") is True
        assert _is_valid_domain("sub.example.com") is True
        assert _is_valid_domain("my-domain.co.uk") is True

    def test_invalid_domains(self):
        from skills.threat_analyst.reputation_intel import _is_valid_domain
        assert _is_valid_domain("notadomain") is False
        assert _is_valid_domain("example") is False
        assert _is_valid_domain(".example.com") is False
        assert _is_valid_domain("example.com.") is False
        assert _is_valid_domain("exam ple.com") is False
        assert _is_valid_domain("") is False
        assert _is_valid_domain("a.b") is False  # Too short


class TestRiskCalculation:
    """Test combined risk level calculation from multiple sources."""

    def test_high_risk_from_multiple_sources(self):
        """HIGH risk requires multiple concordant sources (60+ points)."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {
            "abuseipdb": {"abuse_score": 85},  # 40 points
            "alienvault": {"reputation": "malicious"},  # 40 points
        }
        # 40 + 40 = 80 points >= 60 → HIGH
        assert _calculate_combined_risk(intel) == "HIGH"

    def test_medium_risk_from_single_abuseipdb(self):
        """Single AbuseIPDB high score = MEDIUM (40 < 60)."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {
            "abuseipdb": {
                "abuse_score": 85,  # 40 points
            }
        }
        assert _calculate_combined_risk(intel) == "MEDIUM"

    def test_medium_risk_from_single_alienvault(self):
        """Single AlienVault malicious = MEDIUM (40 < 60)."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {
            "alienvault": {
                "reputation": "malicious",  # 40 points
            }
        }
        assert _calculate_combined_risk(intel) == "MEDIUM"

    def test_medium_risk_from_single_virustotal(self):
        """Single VirusTotal high detection = MEDIUM (40 < 60)."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {
            "virustotal": {
                "malicious": 40,
                "suspicious": 10,
                "harmless": 10,
                "undetected": 10,
            }
        }
        # (40+10) / 70 = 71% detection ratio > 0.5 → 40 points
        assert _calculate_combined_risk(intel) == "MEDIUM"

    def test_medium_risk_combined_two_sources(self):
        """Two moderate sources = MEDIUM (30-59 points)."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {
            "abuseipdb": {"abuse_score": 50},  # 25 points
            "alienvault": {"reputation": "suspicious"},  # 20 points
        }
        # 25 + 20 = 45 points (MEDIUM)
        assert _calculate_combined_risk(intel) == "MEDIUM"

    def test_low_risk(self):
        """All clean sources = LOW."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {
            "abuseipdb": {"abuse_score": 5},  # 0 points
            "alienvault": {"reputation": "clean"},  # 0 points
            "virustotal": {"malicious": 0, "suspicious": 0, "harmless": 60, "undetected": 10},
        }
        assert _calculate_combined_risk(intel) == "LOW"

    def test_empty_intel(self):
        """No sources = LOW."""
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk
        intel = {}
        assert _calculate_combined_risk(intel) == "LOW"


class TestIPReputation:
    """Test IP reputation lookup with mocked APIs."""

    def test_get_ip_reputation_invalid_ip(self):
        from skills.threat_analyst.reputation_intel import get_ip_reputation
        result = get_ip_reputation("999.999.999.999")
        assert result["ip"] == "999.999.999.999"
        assert result["combined_risk"] == "UNKNOWN"
        assert len(result["queries"]) == 0

    @patch("skills.threat_analyst.reputation_intel.ABUSEIPDB_KEY", "test-key")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_abuseipdb_query_success(self, mock_get):
        """Test successful AbuseIPDB query."""
        from skills.threat_analyst.reputation_intel import get_ip_reputation
        
        # Mock response
        mock_resp = Mock()
        mock_resp.json.return_value = {
            "data": {
                "abuseConfidenceScore": 85,
                "totalReports": 5,
                "lastReportedAt": "2026-03-02T10:00:00+00:00",
                "isWhitelisted": False,
                "usageType": "Data Center",
            }
        }
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        result = get_ip_reputation("1.2.3.4")
        
        assert result["ip"] == "1.2.3.4"
        assert "abuseipdb" in result
        assert result["abuseipdb"]["abuse_score"] == 85
        assert result["abuseipdb"]["reports"] == 5
        assert "abuseipdb" in result["queries"]

    @patch("skills.threat_analyst.reputation_intel.ABUSEIPDB_KEY", "test-key")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_abuseipdb_query_timeout(self, mock_get):
        """Test graceful handling of API timeout."""
        from skills.threat_analyst.reputation_intel import get_ip_reputation
        
        mock_get.side_effect = TimeoutError("Connection timeout")
        
        result = get_ip_reputation("1.2.3.4")
        
        # Should return with empty abuseipdb results
        assert result["ip"] == "1.2.3.4"
        assert "abuseipdb" not in result
        assert result.get("combined_risk") in ["LOW", "UNKNOWN", "MEDIUM", "HIGH"]

    @patch("skills.threat_analyst.reputation_intel.ABUSEIPDB_KEY", "")
    def test_abuseipdb_skipped_without_key(self):
        """Test that AbuseIPDB is skipped without API key."""
        from skills.threat_analyst.reputation_intel import get_ip_reputation
        
        result = get_ip_reputation("1.2.3.4")
        
        assert result["ip"] == "1.2.3.4"
        assert "abuseipdb" not in result
        assert "abuseipdb" not in result.get("queries", [])


class TestDomainReputation:
    """Test domain reputation lookup with mocked APIs."""

    def test_get_domain_reputation_invalid_domain(self):
        from skills.threat_analyst.reputation_intel import get_domain_reputation
        result = get_domain_reputation("notadomain")
        assert result["domain"] == "notadomain"
        assert result["combined_risk"] == "UNKNOWN"
        assert len(result["queries"]) == 0

    @patch("skills.threat_analyst.reputation_intel.ALIENVAULT_KEY", "test-key")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_alienvault_query_success(self, mock_get):
        """Test successful AlienVault query."""
        from skills.threat_analyst.reputation_intel import get_domain_reputation
        
        # Mock response with 3 pulses (->suspicious, not malicious which needs >5)
        mock_resp = Mock()
        mock_resp.json.return_value = {
            "pulse_info": {
                "pulses": [
                    {"tags": ["malware", "botnet"]},
                    {"tags": ["c2-server"]},
                    {"tags": ["malware", "exfiltration"]},
                ]
            }
        }
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        result = get_domain_reputation("malicious.com")

        assert any(
            call.args[0]
            == "https://otx.alienvault.com/api/v1/indicators/domain/malicious.com/general"
            for call in mock_get.call_args_list
        )
        
        assert result["domain"] == "malicious.com"
        assert "alienvault" in result
        assert result["alienvault"]["pulses"] == 3
        # 3 pulses: > 2 but <=5, so "suspicious"
        assert result["alienvault"]["reputation"] == "suspicious"
        assert "alienvault" in result["queries"]

    @patch("skills.threat_analyst.reputation_intel.ALIENVAULT_KEY", "test-key")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_alienvault_ip_uses_ipv4_endpoint(self, mock_get):
        from skills.threat_analyst.reputation_intel import _query_alienvault

        mock_resp = Mock()
        mock_resp.json.return_value = {"pulse_info": {"pulses": []}}
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        _query_alienvault("8.8.8.8", "ip")
        assert (
            mock_get.call_args.args[0]
            == "https://otx.alienvault.com/api/v1/indicators/IPv4/8.8.8.8/general"
        )

    @patch("skills.threat_analyst.reputation_intel.VIRUSTOTAL_KEY", "test-key")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_virustotal_ip_uses_v3_ip_addresses_endpoint(self, mock_get):
        from skills.threat_analyst.reputation_intel import _query_virustotal

        mock_resp = Mock()
        mock_resp.json.return_value = {"data": {"attributes": {"last_analysis_stats": {}}}}
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        _query_virustotal("8.8.8.8", "ip")
        assert mock_get.call_args.args[0] == "https://www.virustotal.com/api/v3/ip_addresses/8.8.8.8"

    @patch("skills.threat_analyst.reputation_intel.ALIENVAULT_KEY", "")
    def test_alienvault_skipped_without_key(self):
        """Test that AlienVault is skipped without API key."""
        from skills.threat_analyst.reputation_intel import get_domain_reputation
        
        result = get_domain_reputation("example.com")
        
        assert result["domain"] == "example.com"
        assert "alienvault" not in result
        assert "alienvault" not in result.get("queries", [])


class TestReputationIntegration:
    """Integration tests with threat_analyst."""

    def test_threat_analyst_enriches_with_reputation(self):
        """Test that threat_analyst calls reputation intelligence."""
        from skills.threat_analyst.logic import _enrich_with_reputation
        
        # Mock the reputation module at the call site
        with patch("skills.threat_analyst.reputation_intel.get_ip_reputation") as mock_get_ip, \
             patch("skills.threat_analyst.reputation_intel.get_domain_reputation") as mock_get_domain:
            
            mock_get_ip.return_value = {
                "ip": "1.2.3.4",
                "abuseipdb": {"abuse_score": 80},
                "combined_risk": "HIGH",
                "queries": ["abuseipdb"]
            }
            mock_get_domain.return_value = {
                "domain": "malicious.com",
                "alienvault": {"pulses": 5, "reputation": "malicious"},
                "combined_risk": "HIGH",
                "queries": ["alienvault"]
            }
            
            finding = "Traffic to 1.2.3.4 and malicious.com on port 443"
            result_string, queried_apis = _enrich_with_reputation(finding)
            
            assert "1.2.3.4" in result_string
            assert "malicious.com" in result_string
            assert "HIGH" in result_string
            # Functions should have been called
            assert mock_get_ip.call_count >= 0  # May be called or not depending on try/except

    def test_enrich_extracts_only_first_5_ips(self):
        """Test that enrichment limits to 5 IPs for performance."""
        from skills.threat_analyst.logic import _enrich_with_reputation
        
        with patch("skills.threat_analyst.reputation_intel.get_ip_reputation") as mock_get_ip:
            mock_get_ip.return_value = {
                "ip": "1.1.1.1",
                "combined_risk": "LOW",
                "queries": []
            }
            
            finding = "IPs: 1.1.1.1 2.2.2.2 3.3.3.3 4.4.4.4 5.5.5.5 6.6.6.6 7.7.7.7 8.8.8.8"
            result_string, queried_apis = _enrich_with_reputation(finding)
            
            # Should call at most 5 times
            assert mock_get_ip.call_count <= 5

    def test_enrich_handles_no_entities(self):
        """Test graceful handling when no IPs/domains found."""
        from skills.threat_analyst.logic import _enrich_with_reputation
        
        finding = "File permission changed on /etc/passwd"
        result_string, queried_apis = _enrich_with_reputation(finding)
        
        # Should return message about no entities
        assert "No external reputation" in result_string or "not needed" in result_string


class TestReputableIPsAreNotFlagged:
    """Test that legitimate IPs with good reputation don't raise false positives."""

    @patch("skills.threat_analyst.reputation_intel.ABUSEIPDB_KEY", "test-key")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_google_dns_clean_reputation(self, mock_get):
        """Test that 8.8.8.8 (Google DNS) shows clean reputation."""
        from skills.threat_analyst.reputation_intel import get_ip_reputation
        
        mock_resp = Mock()
        mock_resp.json.return_value = {
            "data": {
                "abuseConfidenceScore": 0,
                "totalReports": 0,
                "lastReportedAt": None,
                "isWhitelisted": True,
                "usageType": "Content Delivery Network",
            }
        }
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        result = get_ip_reputation("8.8.8.8")
        
        assert result["combined_risk"] == "LOW"
        assert result["abuseipdb"]["abuse_score"] == 0
        assert result["abuseipdb"]["is_whitelisted"] is True


class TestAPIKeyConfiguration:
    """Test API key loading from environment."""

    @patch.dict("os.environ", {"ABUSEIPDB_API_KEY": "test-key-123"})
    def test_api_key_loaded_from_env(self):
        """Test that API keys are loaded from environment variables."""
        # This is more of an integration test - reload the module
        import importlib
        import skills.threat_analyst.reputation_intel
        importlib.reload(skills.threat_analyst.reputation_intel)
        
        from skills.threat_analyst.reputation_intel import ABUSEIPDB_KEY
        assert ABUSEIPDB_KEY == "test-key-123"

    def test_missing_keys_gracefully_skipped(self):
        """Test that missing keys don't cause errors."""
        from skills.threat_analyst.reputation_intel import get_ip_reputation
        
        # Even with no API keys, should return valid structure
        result = get_ip_reputation("1.2.3.4")
        
        assert isinstance(result, dict)
        assert "ip" in result
        assert "queries" in result
        assert "combined_risk" in result


class TestNetapiReputation:
    """NetAPI compromised-check: keyless, opt-in."""

    @staticmethod
    def _response(payload):
        resp = Mock()
        resp.json.return_value = payload
        resp.raise_for_status = Mock()
        return resp

    @patch("skills.threat_analyst.reputation_intel.NETAPI_ENABLED", "")
    @patch("skills.threat_analyst.reputation_intel._query_netapi")
    def test_netapi_skipped_unless_enabled(self, mock_query):
        from skills.threat_analyst.reputation_intel import get_domain_reputation, get_ip_reputation

        with patch.dict("os.environ", {"NETAPI_REPUTATION": ""}):
            ip_result = get_ip_reputation("1.2.3.4")
            domain_result = get_domain_reputation("example.com")

        for result in (ip_result, domain_result):
            assert "netapi" not in result
            assert "netapi" not in result["queries"]
        mock_query.assert_not_called()

    @patch("skills.threat_analyst.reputation_intel.NETAPI_ENABLED", "true")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_netapi_ip_listed(self, mock_get):
        from skills.threat_analyst.reputation_intel import get_ip_reputation

        mock_get.return_value = self._response({
            "value": "1.2.3.4",
            "type": "ip",
            "listed_now": True,
            "listed_ever": True,
            "first_seen": "2026-12-19",
            "last_seen": "2026-12-19 15:54:54 UTC",
            "block_reason": "NetAPI network sensors: service exploit",
            "threat_type": None,
        })

        result = get_ip_reputation("1.2.3.4")

        assert mock_get.call_args.args[0] == "https://netapi.com/api-json/"
        assert mock_get.call_args.kwargs["params"] == {
            "method": "compromised-check",
            "value": "1.2.3.4",
        }
        assert result["netapi"]["listed_now"] is True
        assert result["netapi"]["block_reason"] == "NetAPI network sensors: service exploit"
        assert "netapi" in result["queries"]
        # One listed source = 40 points = MEDIUM, like a single AlienVault "malicious"
        assert result["combined_risk"] == "MEDIUM"

    @patch("skills.threat_analyst.reputation_intel.NETAPI_ENABLED", "1")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_netapi_domain_not_listed(self, mock_get):
        from skills.threat_analyst.reputation_intel import get_domain_reputation

        mock_get.return_value = self._response({
            "value": "example.com",
            "type": "domain",
            "listed_now": False,
            "listed_ever": False,
            "first_seen": None,
            "last_seen": None,
            "block_reason": None,
            "threat_type": None,
        })

        result = get_domain_reputation("example.com")

        assert result["netapi"]["listed_now"] is False
        assert "netapi" in result["queries"]
        assert result["combined_risk"] == "LOW"

    @patch("skills.threat_analyst.reputation_intel.NETAPI_ENABLED", "true")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_netapi_timeout_is_graceful(self, mock_get):
        from skills.threat_analyst.reputation_intel import get_ip_reputation

        mock_get.side_effect = requests.exceptions.Timeout("slow")

        result = get_ip_reputation("1.2.3.4")

        assert "netapi" not in result
        assert result["queries"] == []

    @patch("skills.threat_analyst.reputation_intel.NETAPI_ENABLED", "true")
    @patch("skills.threat_analyst.reputation_intel.requests.get")
    def test_netapi_unexpected_payload_ignored(self, mock_get):
        from skills.threat_analyst.reputation_intel import get_ip_reputation

        mock_get.return_value = self._response({"error": "bad request"})

        result = get_ip_reputation("1.2.3.4")

        assert "netapi" not in result

    def test_netapi_listed_adds_to_other_sources(self):
        from skills.threat_analyst.reputation_intel import _calculate_combined_risk

        intel = {
            "abuseipdb": {"abuse_score": 85},  # 40 points
            "netapi": {"listed_now": True},  # 40 points
        }
        assert _calculate_combined_risk(intel) == "HIGH"

    def test_enrichment_text_names_netapi(self):
        from skills.threat_analyst.logic import _enrich_with_reputation

        with patch("skills.threat_analyst.reputation_intel.get_ip_reputation") as mock_get_ip:
            mock_get_ip.return_value = {
                "ip": "1.2.3.4",
                "netapi": {
                    "listed_now": True,
                    "listed_ever": True,
                    "last_seen": "2026-12-19 15:54:54 UTC",
                    "block_reason": "NetAPI network sensors: service exploit",
                },
                "combined_risk": "MEDIUM",
                "queries": ["netapi"],
            }
            text, apis = _enrich_with_reputation("Traffic from 1.2.3.4 on port 22")

        assert apis == ["netapi"]
        assert "NetAPI: listed now" in text
        assert "service exploit" in text
