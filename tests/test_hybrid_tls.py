"""The HTTPS client must link a bundled OpenSSL that can offer ML-KEM."""

import unittest

from ebiblebench.hybrid_tls import bundled_openssl_version, install


class HybridTlsTests(unittest.TestCase):
    def test_bundled_openssl_is_new_enough_for_mlkem(self):
        reported = install()
        self.assertEqual(reported, bundled_openssl_version())
        major, minor = (int(part) for part in reported.split()[1].split(".")[:2])
        self.assertGreaterEqual((major, minor), (3, 5))
        self.assertEqual(install(), reported)
