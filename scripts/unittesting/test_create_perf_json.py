# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

import io
import unittest
import sys
from pathlib import Path

# Add create_perf_json.py directory to the path before importing.
_script_dir = Path(__file__).resolve().parent
sys.path.append(str(_script_dir.parent))

from create_perf_json import Model

class TestModel(unittest.TestCase):

    def test_extract_pebs_formula(self):
        """Test formulas which use $PEBS but do not include min() or max()."""
        tests = [
            (
                'EVENT.A*$PEBS',
                'EVENT.A * EVENT.A:R',
            ),
            (
                'EVENT.A + cpu_core@EVENT.B@*$PEBS',
                'EVENT.A + cpu_core@EVENT.B@ * cpu_core@EVENT.B@R',
            ),
        ]

        for input, expected_result in tests:
            with self.subTest(input=input, expected_result=expected_result):
                self.assertEqual(expected_result, Model.extract_pebs_formula(input))

    def test_extract_pebs_formula_with_min_max(self):
        """Test formulas which use $PEBS and also min() or max()."""
        tests = [
            (
                'EVENT.A*min( $PEBS, 4) / EVENT.B',
                'EVENT.A * min(EVENT.A:R, 4) / EVENT.B',
            ),
            (
                'EVENT.A*min($PEBS, 2) / (1 + EVENT.B*max($PEBS, 8))',
                'EVENT.A * min(EVENT.A:R, 2) / (1 + EVENT.B * max(EVENT.B:R, 8))',
            ),
            (
                'EVENT.A*min($PEBS, 9 * test_info) * (1 + (cpu_core@EVENT.B@ / cpu_core@EVENT.C@) / 2) / test_info_2',
                'EVENT.A * min(EVENT.A:R, 9 * test_info) * (1 + cpu_core@EVENT.B@ / cpu_core@EVENT.C@ / 2) / test_info_2',
            ),
            (
                '(cpu_core@EVENT.A@*min($PEBS, 24 * test_info) + cpu_core@EVENT.B@*min($PEBS, 24 - test_info) * (1 - (cpu_core@EVENT.C@ / (cpu_core@EVENT.D@ + cpu_core@EVENT.E@)))) * 5',
                '(cpu_core@EVENT.A@ * min(cpu_core@EVENT.A@R, 24 * test_info) + cpu_core@EVENT.B@ * min(cpu_core@EVENT.B@R, 24 - test_info) * (1 - cpu_core@EVENT.C@ / (cpu_core@EVENT.D@ + cpu_core@EVENT.E@))) * 5',
            )
        ]

        for input, expected_result in tests:
            with self.subTest(input=input, expected_result=expected_result):
                self.assertEqual(expected_result, Model.extract_pebs_formula(input))

    def test_related_metrics_only_include_available_metrics(self):
        """Only metrics available on the target CPU are listed as related."""
        csv_data = '\n'.join([
            'TMA,Version,5.0-full,,,,,,,,',
            'Key,Level1,DMR,BDW,HSW,IVB,SNB,Metric Description,Metric Group,Locate-with,Threshold',
            'BE/Mem,Data_Sharing,EVENT.A,EVENT.A,,,EVENT.A,Data sharing metric.,,EVENT.A,> 0.05; $issueSyncxn',
            'BE/Mem,Contested_Accesses,EVENT.B,EVENT.B,,,EVENT.B,Contested accesses metric.,,,> 0.05; $issueSyncxn',
            'BE/Mem,Other_Local_Cache,EVENT.C,,,,#NA,Other local cache metric.,,,> 0.05; $issueSyncxn',
            'BE/Mem,False_Sharing,EVENT.D,OFFCORE_RESPONSE.DEMAND_RFO.L3_HIT.SNOOP_HITM,,,EVENT.D,False sharing metric.,,,> 0.05; $issueSyncxn',
            'BE/Mem,Split_Stores,EVENT.A,EVENT.A,,,EVENT.A,Split stores metric.,,,> 0.05; $issueSpSt',
            'BE/Mem,Port_4,EVENT.B,,,,#NA,Port 4 metric.,,,> 0.05; $issueSpSt',
        ]) + '\n'
        events = {
            'EVENT.A': object(),
            'EVENT.B': object(),
            'EVENT.C': object(),
            'EVENT.D': object(),
        }

        # On DMR, all four $issueSyncxn metrics and both $issueSpSt metrics exist.
        dmr = Model('DMR', 'diamondrapids', 'v1', {'GenuineIntel-18-1'}, {})
        dmr_formulas = []
        dmr.extract_tma_metrics(io.StringIO(csv_data), 'cpu', events, dmr_formulas)
        dmr_by_name = {m['MetricName']: m for m in dmr_formulas}
        self.assertEqual(
            dmr_by_name['tma_data_sharing']['PublicDescription'],
            'Data sharing metric. Sample with: EVENT.A. '
            'Related metrics: tma_contested_accesses, tma_false_sharing, tma_other_local_cache'
        )
        self.assertEqual(
            dmr_by_name['tma_split_stores']['PublicDescription'],
            'Split stores metric. Related metrics: tma_port_4'
        )

        # On BDW-DE, Other_Local_Cache is #NA, Port_4 is #NA, and False_Sharing
        # is dropped due to missing OFFCORE_RESPONSE.DEMAND_RFO.L3_HIT.SNOOP_HITM.
        bdw_de = Model('BDW-DE', 'broadwellde', 'v1', {'GenuineIntel-6-56'}, {})
        bdw_de_formulas = []
        bdw_de.extract_tma_metrics(io.StringIO(csv_data), 'cpu', events, bdw_de_formulas)
        bdw_de_by_name = {m['MetricName']: m for m in bdw_de_formulas}
        self.assertNotIn('tma_other_local_cache', bdw_de_by_name)
        self.assertNotIn('tma_false_sharing', bdw_de_by_name)
        self.assertNotIn('tma_port_4', bdw_de_by_name)
        self.assertEqual(
            bdw_de_by_name['tma_data_sharing']['PublicDescription'],
            'Data sharing metric. Sample with: EVENT.A. Related metrics: tma_contested_accesses'
        )
        self.assertEqual(
            bdw_de_by_name['tma_contested_accesses']['PublicDescription'],
            'Contested accesses metric. Related metrics: tma_data_sharing'
        )
        # No available related metrics for Split_Stores: do not append an empty list.
        self.assertEqual(
            bdw_de_by_name['tma_split_stores']['BriefDescription'],
            'Split stores metric.'
        )
        self.assertNotIn('PublicDescription', bdw_de_by_name['tma_split_stores'])
