"""Acceptance tests for percentage-of-reading standard uncertainty.

Covers the new certificate term end to end through the HTTP contract:
  * percent contribution is based on the converted output value magnitude;
  * the largest contribution over a zero-crossing interval is included;
  * range checks use the new uncertainty and closed edges (exact touch passes);
  * legacy absolute-only certificates and issued proofs keep their meaning;
  * two same-center candidates where only the percent one overflows leave a
    reviewable rejection inside a proof that survives server/database reopen.
"""

import json
import tempfile
import threading
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from measureaccord.api import Server
from measureaccord import metrology

EXAMPLE = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "temperature.json")
    .read_text(encoding="utf-8")
)


class MetrologyPercentTests(unittest.TestCase):
    def cert(self, **over):
        body = {
            "scale": "1",
            "offset": "0",
            "standard_uncertainty": "0",
            "output_unit": "m",
        }
        body.update(over)
        return body

    def test_percent_term_uses_converted_output_absolute_value(self):
        # 10 mm reading converted to 0.01 m canonical; 1% of it is 0.0001 m.
        signal = metrology.Signal(Decimal("0.01"), Decimal("0"))
        output = metrology.apply_certificate(
            signal, self.cert(standard_uncertainty_percent="1")
        )
        self.assertEqual(output.value, Decimal("0.01"))
        self.assertEqual(output.standard, Decimal("0.0001"))
        self.assertEqual(
            output.evidence(),
            {"value": "0.01", "standard_uncertainty": "0.0001",
             "min": "0.0099", "max": "0.0101"},
        )

    def test_percent_is_rss_combined_with_absolute_and_upstream(self):
        # Zero incoming band keeps the percent basis exactly at the center;
        # the certificate absolute term and the percent term combine by RSS.
        signal = metrology.Signal(Decimal("0.01"), Decimal("0"))
        cert = self.cert(standard_uncertainty="0.00004",
                          standard_uncertainty_percent="1")
        output = metrology.apply_certificate(signal, cert)
        with localcontext() as ctx:
            ctx.prec = metrology.PRECISION
            expected = (Decimal("0.00004") ** 2
                        + (Decimal("0.01") * Decimal("0.01")) ** 2).sqrt()
        self.assertEqual(output.standard, expected)
        self.assertEqual(output.evidence()["standard_uncertainty"],
                         format(expected, "f"))

    def test_zero_crossing_interval_takes_farthest_endpoint(self):
        # Center exactly zero with a +/-0.0002 m band: the converted interval
        # crosses zero and its farthest endpoint is |0.0002|. A center-only
        # evaluation would give a zero percent term here.
        signal = metrology.Signal(Decimal("0"), Decimal("0.0002"))
        cert = self.cert(standard_uncertainty_percent="10")  # 10%
        basis = metrology.relative_basis(signal, Decimal("1"), Decimal("0"))
        self.assertEqual(basis, Decimal("0.0002"))
        output = metrology.apply_certificate(signal, cert)
        with localcontext() as ctx:
            ctx.prec = metrology.PRECISION
            expected = (Decimal("0.0002") ** 2
                        + (Decimal("0.1") * Decimal("0.0002")) ** 2).sqrt()
        self.assertEqual(output.standard, expected)
        self.assertGreater(output.envelope.high, Decimal("0.0002"))

    def test_negative_and_malformed_percent_rejected(self):
        with self.assertRaises(ValueError):
            metrology.percentage("-0.5")
        with self.assertRaises(ValueError):
            metrology.percentage("nope")
        with self.assertRaises(ValueError):
            metrology.relative_declaration(
                self.cert(standard_uncertainty_percent="1",
                          relative_standard_uncertainty="0.01")
            )

    def test_legacy_certificate_matches_original_formula_exactly(self):
        signal = metrology.from_reading(
            {"value": "15", "unit": "mm", "standard_uncertainty": "0.03"}
        )
        cert = {"scale": "-1", "offset": "0.03",
                "standard_uncertainty": "40", "output_unit": "um"}
        with localcontext() as ctx:
            ctx.prec = metrology.PRECISION
            scale = metrology.number(cert["scale"])
            extra = metrology.uncertainty(cert["standard_uncertainty"], cert["output_unit"])
            legacy = ((signal.standard * scale) ** 2 + extra ** 2).sqrt()
        output = metrology.apply_certificate(signal, cert)
        self.assertEqual(output.standard, legacy)
        self.assertEqual(
            output.evidence(),
            {"value": "0.015", "standard_uncertainty": "0.000050",
             "min": "0.014950", "max": "0.015050"},
        )

    def test_percent_zero_is_indistinguishable_from_absent(self):
        signal = metrology.Signal(Decimal("0.01"), Decimal("0"))
        absent = metrology.apply_certificate(signal, self.cert())
        zero = metrology.apply_certificate(
            signal, self.cert(standard_uncertainty_percent="0")
        )
        self.assertEqual(zero.evidence(), absent.evidence())


class PercentHTTPWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "catalog.sqlite"
        self.start()

    def start(self):
        self.server = Server(("127.0.0.1", 0), self.database)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.stop, self.server, self.thread)

    @staticmethod
    def stop(server, thread):
        if thread.is_alive():
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()

    def reopen(self):
        self.stop(self.server, self.thread)
        self.start()

    def call(self, route, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/{route}", data, headers)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def post(self, resource, body):
        status, result = self.call(resource, body)
        self.assertEqual(status, 201, result)
        return result

    def preview(self, query):
        status, result = self.call("assessments/preview", query)
        self.assertEqual(status, 200, result)
        return result

    def base_length_catalog(self, target_max="0.00101"):
        self.post("labs", {"id": "met", "name": "Metrology Lab"})
        self.post("instruments", {"id": "src", "lab": "met",
                                  "unit": "mm", "min": "0", "max": "50"})
        self.post("instruments", {"id": "dst", "lab": "met",
                                  "unit": "m", "min": "0", "max": target_max})

    def certificate(self, cid, **over):
        body = {
            "id": cid, "source": "src", "target": "dst", "issuer": "met",
            "input_unit": "mm", "output_unit": "m", "min": "0", "max": "50",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z",
        }
        body.update(over)
        return body

    def reading(self, rid="r1", value="1", uncertainty="0", unit="mm"):
        return {"id": rid, "instrument": "src", "unit": unit, "value": value,
                "standard_uncertainty": uncertainty,
                "observed_at": "2026-06-01T08:00:00Z"}

    QUERY = {"reading": "r1", "target": "dst", "acceptor": "met",
             "at": "2026-06-02T00:00:00Z"}

    def test_exact_boundary_touch_passes_and_hair_over_fails(self):
        self.base_length_catalog(target_max="0.00101")
        self.post("readings", self.reading())

        # 1% of the 0.001 m output is exactly 0.00001 m, so the closed
        # envelope edge lands exactly on the destination range maximum.
        self.post("certificates", self.certificate(
            "C-EDGE", standard_uncertainty="0", standard_uncertainty_percent="1"))
        edge = self.preview(self.QUERY)
        self.assertEqual(edge["status"], "UNIQUE_PATH")
        self.assertEqual(edge["paths"][0]["certificates"], ["C-EDGE"])
        self.assertEqual(edge["paths"][0]["result"]["max"], "0.00101")

        # A marginally larger percentage pushes the same center over the edge.
        self.post("certificates", self.certificate(
            "C-OVER", standard_uncertainty="0", standard_uncertainty_percent="1.0001"))
        over = self.preview(self.QUERY)
        self.assertEqual(over["status"], "UNIQUE_PATH")
        self.assertEqual([p["certificates"] for p in over["paths"]], [["C-EDGE"]])
        self.assertIn(
            {"prefix": [], "certificate": "C-OVER",
             "reason": "destination_range_exceeded"},
            over["rejections"],
        )

    def test_only_percent_candidate_overflows_then_proof_reopens_for_review(self):
        self.base_length_catalog()
        self.post("readings", self.reading())
        # Candidate 1: plain absolute uncertainty, comfortably inside range.
        self.post("certificates", self.certificate(
            "C-KEEP", standard_uncertainty="0.000001"))
        # Candidate 2: identical center (scale/offset/reading unchanged) but a
        # 1.1% relative term that widens the envelope past dst max 0.00101 m.
        self.post("certificates", self.certificate(
            "C-PCT", standard_uncertainty="0", standard_uncertainty_percent="1.1"))

        preview = self.preview(self.QUERY)
        self.assertEqual(preview["status"], "UNIQUE_PATH")
        self.assertEqual([p["certificates"] for p in preview["paths"]], [["C-KEEP"]])
        self.assertEqual(
            preview["paths"][0]["result"],
            {"value": "0.001", "standard_uncertainty": "0.000001",
             "min": "0.000999", "max": "0.001001"},
        )
        self.assertIn(
            {"prefix": [], "certificate": "C-PCT",
             "reason": "destination_range_exceeded"},
            preview["rejections"],
        )

        # Publish the replayable decision; identical issuance is idempotent.
        status, proof = self.call("proofs", self.QUERY)
        self.assertEqual(status, 201)
        self.assertEqual(proof["assessment"], preview)
        proof_id = proof["id"]
        self.assertEqual(self.call("proofs", self.QUERY), (201, proof))

        # Reopen the database in a fresh server process-equivalent and retrieve
        # the signed evidence; the rejection rationale must survive the reopen.
        self.reopen()
        status, reopened = self.call(f"proofs/{proof_id}")
        self.assertEqual(status, 200)
        self.assertEqual(reopened, proof)

        status, verified = self.call(f"proofs/{proof_id}/verify")
        self.assertEqual(status, 200)
        self.assertTrue(verified["digest_matches"])
        self.assertTrue(verified["replay_matches"])
        self.assertTrue(verified["valid"])

        stored = reopened["assessment"]
        self.assertEqual(stored["status"], "UNIQUE_PATH")
        self.assertEqual([p["certificates"] for p in stored["paths"]], [["C-KEEP"]])
        self.assertIn(
            {"prefix": [], "certificate": "C-PCT",
             "reason": "destination_range_exceeded"},
            stored["rejections"],
        )
        self.assertEqual(self.preview(self.QUERY), preview)

    def test_zero_crossing_interval_max_can_decide_admissibility(self):
        self.post("labs", {"id": "met", "name": "Metrology Lab"})
        self.post("instruments", {"id": "gauge", "lab": "met",
                                  "unit": "mm", "min": "-10", "max": "10"})
        # Destination span is exactly the bare reading band (+/-0.0002 m).
        self.post("instruments", {"id": "tight", "lab": "met",
                                  "unit": "m", "min": "-0.0002", "max": "0.0002"})
        self.post("readings", {"id": "r0", "instrument": "gauge", "unit": "m",
                               "value": "0", "standard_uncertainty": "0.0002",
                               "observed_at": "2026-06-01T08:00:00Z"})
        self.post("certificates", {
            "id": "C-ZERO", "source": "gauge", "target": "tight", "issuer": "met",
            "input_unit": "mm", "output_unit": "m", "min": "-10", "max": "10",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "standard_uncertainty_percent": "10",
            "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z",
        })
        query = {"reading": "r0", "target": "tight", "acceptor": "met",
                 "at": "2026-06-02T00:00:00Z"}

        result = self.preview(query)
        # Center-only percent would be zero and the bare band would touch the
        # destination edges exactly; the interval-max term widens past them.
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertEqual(result["reason"], "no_admissible_path")
        self.assertIn(
            {"prefix": [], "certificate": "C-ZERO",
             "reason": "destination_range_exceeded"},
            result["rejections"],
        )

        # Control: the same setup without a percent term passes by exact touch.
        self.post("certificates", {
            "id": "C-PLAIN", "source": "gauge", "target": "tight", "issuer": "met",
            "input_unit": "mm", "output_unit": "m", "min": "-10", "max": "10",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z",
        })
        control = self.preview(query)
        self.assertEqual(control["status"], "UNIQUE_PATH")
        self.assertEqual(control["paths"][0]["certificates"], ["C-PLAIN"])
        self.assertEqual(control["paths"][0]["result"],
                         {"value": "0", "standard_uncertainty": "0.0002",
                          "min": "-0.0002", "max": "0.0002"})

    def test_percent_uncertainty_widens_next_certificate_range_check(self):
        self.post("labs", {"id": "met", "name": "Metrology Lab"})
        self.post("instruments", {"id": "A", "lab": "met",
                                   "unit": "mm", "min": "0", "max": "50"})
        self.post("instruments", {"id": "B", "lab": "met",
                                   "unit": "m", "min": "0", "max": "1"})
        self.post("instruments", {"id": "C", "lab": "met",
                                   "unit": "m", "min": "0", "max": "1"})
        self.post("readings", {"id": "r", "instrument": "A", "unit": "mm",
                               "value": "10", "standard_uncertainty": "0",
                               "observed_at": "2026-06-01T08:00:00Z"})
        # Hop 1 adds a 1% term: output band is [0.0099, 0.0101] m.
        self.post("certificates", {
            "id": "H1", "source": "A", "target": "B", "issuer": "met",
            "input_unit": "mm", "output_unit": "m", "min": "0", "max": "50",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "standard_uncertainty_percent": "1",
            "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z",
        })
        # Hop 2's input range is only +/- 0.00005 m around the center.
        self.post("certificates", {
            "id": "H2", "source": "B", "target": "C", "issuer": "met",
            "input_unit": "m", "output_unit": "m",
            "min": "0.00995", "max": "0.01005",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z",
        })
        result = self.preview(
            {"reading": "r", "target": "C", "acceptor": "met",
             "at": "2026-06-02T00:00:00Z"})
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertIn(
            {"prefix": ["H1"], "certificate": "H2",
             "reason": "certificate_range_exceeded"},
            result["rejections"],
        )

    def test_percent_candidates_through_example_recognition_chain(self):
        for entry in EXAMPLE["records"]:
            self.post(entry["resource"], entry["body"])
        self.post("instruments", {"id": "tight-ref", "lab": "reference", "unit": "K",
                                  "min": "293", "max": "293.21"})
        common = {"source": "probe", "target": "tight-ref", "issuer": "reference",
                  "input_unit": "degC", "output_unit": "K", "min": "-30", "max": "100",
                  "scale": "1", "offset": "0",
                  "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z"}
        self.post("certificates", {**common, "id": "T-KEEP",
                                  "standard_uncertainty": "0.01"})
        self.post("certificates", {**common, "id": "T-PCT",
                                  "standard_uncertainty": "0",
                                  "standard_uncertainty_percent": "0.1"})
        query = {"reading": "run-01", "target": "tight-ref", "acceptor": "review",
                 "at": "2026-06-02T00:00:00Z"}

        result = self.preview(query)
        self.assertEqual(result["status"], "UNIQUE_PATH")
        self.assertEqual([p["certificates"] for p in result["paths"]], [["T-KEEP"]])
        self.assertEqual(
            result["paths"][0]["steps"][0]["recognition_paths"],
            [["review-transfer", "transfer-reference"]],
        )
        self.assertIn(
            {"prefix": [], "certificate": "T-PCT",
             "reason": "destination_range_exceeded"},
            result["rejections"],
        )

        status, proof = self.call("proofs", query)
        self.assertEqual(status, 201)
        self.assertEqual(proof["assessment"], result)
        status, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertEqual(status, 200)
        self.assertTrue(verified["valid"])

    def test_percent_field_validation_and_alias(self):
        self.base_length_catalog()
        self.post("readings", self.reading())

        status, body = self.call("certificates",
                                 self.certificate("C-BAD-NEG",
                                                  standard_uncertainty_percent="-1"))
        self.assertEqual(status, 400)
        self.assertIn("nonnegative", body["error"])

        status, _ = self.call("certificates",
                              self.certificate("C-BAD-TEXT",
                                               standard_uncertainty_percent="0.1%"))
        self.assertEqual(status, 400)

        status, _ = self.call("certificates", self.certificate(
            "C-MULTI", standard_uncertainty_percent="1",
            relative_standard_uncertainty="0.01"))
        self.assertEqual(status, 400)

        # Descriptive alias for the same percent contract is accepted.
        created = self.post("certificates", self.certificate(
            "C-ALIAS", standard_uncertainty_percentage="1"))
        self.assertEqual(created["record"]["id"], "C-ALIAS")
        preview = self.preview(self.QUERY)
        self.assertEqual(preview["status"], "UNIQUE_PATH")
        self.assertEqual(preview["paths"][0]["certificates"], ["C-ALIAS"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
