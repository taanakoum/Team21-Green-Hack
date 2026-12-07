import unittest

from measure_impact import unit_values


class ImpactTests(unittest.TestCase):
    def test_kwh_and_kg_convert_to_wh_and_grams(self):
        result = unit_values({"energy_consumed": .001, "cpu_energy": .0007, "ram_energy": .0003, "gpu_energy": 0, "emissions": .002})
        self.assertAlmostEqual(result["energy_wh"], 1)
        self.assertAlmostEqual(result["cpu_energy_wh"], .7)
        self.assertAlmostEqual(result["ram_energy_wh"], .3)
        self.assertEqual(result["gpu_energy_wh"], 0)
        self.assertAlmostEqual(result["usage_g_co2eq_french_mix"], 2)


if __name__ == "__main__":
    unittest.main()
