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

    def test_resolve_locate_with(self):
        """Test chained ternary evaluation and CPU alias matching for Locate-with."""
        l2_bound = (
            'SNB/JKT ? #NA : IVB/IVT/HSW/HSX/BDW/BDX ? '
            'MEM_LOAD_UOPS_RETIRED.L2_HIT_PS : NVL/DMR ? '
            'MEM_LOAD_RETIRED.L2_HIT_LOCAL : MEM_LOAD_RETIRED.L2_HIT'
        )
        serializing = (
            'NVL/DMR ? STALL_CORE_BOUND.SERIALIZATION : '
            'LNL/ARL/PTL ? BE_STALLS.SCOREBOARD : '
            'SNB/JKT/IVB/IVT/HSW/HSX/BDW/BDX ? #NA : '
            'SKL/KBL/KBLR/CFL/SKX/CLX/CPX ? PARTIAL_RAT_STALLS.SCOREBOARD : '
            'RESOURCE_STALLS.SCOREBOARD'
        )
        ms_switches = 'MTL/ADL/SPR/SPR-HBM ? FRONTEND_RETIRED.MS_FLOWS : IDQ.MS_SWITCHES'
        emr_override = 'SPR ? EVENT.SPR : EMR ? EVENT.EMR : EVENT.DEFAULT'
        load_op = (
            'LNL/PTL/NVL/DMR ? UOPS_DISPATCHED.LOAD : '
            'SNB/JKT/BDW ? #NA : ICL/ICX ? UOPS_DISPATCHED.PORT_2_3 : '
            'UOPS_DISPATCHED.PORT_2_3_10'
        )
        dup_branch = 'CLX/CPX ? EVENT.FIRST : CLX/CPX/ICL ? EVENT.SECOND : EVENT.DEFAULT'

        tests = [
            ('SNB', 'SNB', l2_bound, None),
            ('BDW', 'BDW', l2_bound, 'MEM_LOAD_UOPS_RETIRED.L2_HIT_PS'),
            ('BDW-DE', 'BDW', l2_bound, 'MEM_LOAD_UOPS_RETIRED.L2_HIT_PS'),
            ('DMR', 'DMR', l2_bound, 'MEM_LOAD_RETIRED.L2_HIT_LOCAL'),
            ('GNR', 'GNR', l2_bound, 'MEM_LOAD_RETIRED.L2_HIT'),
            ('DMR', 'DMR', serializing, 'STALL_CORE_BOUND.SERIALIZATION'),
            ('LNL', 'LNL/ARL', serializing, 'BE_STALLS.SCOREBOARD'),
            ('ARL', 'LNL/ARL', serializing, 'BE_STALLS.SCOREBOARD'),
            ('BDW-DE', 'BDW', serializing, None),
            ('SKL', 'SKL/KBL', serializing, 'PARTIAL_RAT_STALLS.SCOREBOARD'),
            ('GNR', 'GNR', serializing, 'RESOURCE_STALLS.SCOREBOARD'),
            ('EMR', 'EMR', ms_switches, 'FRONTEND_RETIRED.MS_FLOWS'),
            ('EMR', 'EMR', emr_override, 'EVENT.EMR'),
            ('ARL', 'LNL/ARL', load_op, 'UOPS_DISPATCHED.LOAD'),
            ('CLX', 'CLX', dup_branch, 'EVENT.FIRST'),
        ]
        for shortname, tma_cpu, lw, expected in tests:
            with self.subTest(shortname=shortname, lw=lw):
                self.assertEqual(
                    expected,
                    Model.resolve_locate_with(shortname, tma_cpu, lw)
                )

    def test_locate_with_filtering(self):
        """Unavailable Locate-with events are omitted from descriptions."""
        csv_data = '\n'.join([
            'TMA,Version,5.0-full,,,,,,,,',
            'Key,Level1,DMR,BDW,HSW,IVB,SNB,Metric Description,Metric Group,Locate-with,Threshold',
            'BE/Mem,Available_Metric,EVENT.A,EVENT.A,,,EVENT.A,Available metric.,UsedGroup,EVENT.A_PS;EVENT.MISSING,> 0.1',
            'BE/Mem,Missing_Locate,EVENT.A,EVENT.A,,,EVENT.A,Metric with missing locate.,UsedGroup,EVENT.MISSING,> 0.1',
        ]) + '\n'
        events = {
            'EVENT.A': object(),
        }

        bdw_de = Model('BDW-DE', 'broadwellde', 'v1', {'GenuineIntel-6-56'}, {})
        formulas = []
        bdw_de.extract_tma_metrics(io.StringIO(csv_data), 'cpu', events, formulas)
        by_name = {m['MetricName']: m for m in formulas}

        # Partially unavailable Locate-with keeps only available events.
        self.assertEqual(
            by_name['tma_available_metric']['PublicDescription'],
            'Available metric. Sample with: EVENT.A_PS'
        )
        # Completely unavailable Locate-with omits "Sample with:".
        self.assertEqual(
            by_name['tma_missing_locate']['BriefDescription'],
            'Metric with missing locate.'
        )
        self.assertNotIn('PublicDescription', by_name['tma_missing_locate'])

    def test_metricgroups_only_include_used_groups(self):
        """metricgroups only includes groups referenced by saved metrics."""
        csv_data = '\n'.join([
            'TMA,Version,5.0-full,,,,,,,,,,',
            'Key,Level1,Level2,DMR,BDW,HSW,IVB,SNB,Metric Description,Metric Group,Locate-with,Threshold',
            'BE/Mem,Available_Metric,,EVENT.A,EVENT.A,,,EVENT.A,Available metric.,UsedGroup,,> 0.1',
            'BE/Mem,,Child_Only_DMR,EVENT.B,,,,#NA,DMR child metric.,DmrOnlyGroup,,> 0.1; $issueDmrOnly',
            'BE/Mem,Dropped_Metric,,EVENT.C,OFFCORE_RESPONSE.DEMAND_RFO.L3_HIT.SNOOP_HITM,,,EVENT.C,Dropped metric.,DroppedGroup,,> 0.1; $issueDropped',
        ]) + '\n'
        events = {
            'EVENT.A': object(),
            'EVENT.B': object(),
            'EVENT.C': object(),
        }

        dmr = Model('DMR', 'diamondrapids', 'v1', {'GenuineIntel-18-1'}, {})
        dmr.extract_tma_metrics(io.StringIO(csv_data), 'cpu', events, [])
        self.assertIn('UsedGroup', dmr.metricgroups)
        self.assertIn('DmrOnlyGroup', dmr.metricgroups)
        self.assertIn('TopdownL2', dmr.metricgroups)
        self.assertIn('tma_available_metric_group', dmr.metricgroups)
        self.assertIn('tma_issueDmrOnly', dmr.metricgroups)
        self.assertIn('DroppedGroup', dmr.metricgroups)
        self.assertIn('tma_issueDropped', dmr.metricgroups)

        bdw_de = Model('BDW-DE', 'broadwellde', 'v1', {'GenuineIntel-6-56'}, {})
        bdw_de.extract_tma_metrics(io.StringIO(csv_data), 'cpu', events, [])
        self.assertIn('UsedGroup', bdw_de.metricgroups)
        self.assertIn('TopdownL1', bdw_de.metricgroups)
        self.assertIn('tma_L1_group', bdw_de.metricgroups)
        self.assertNotIn('DmrOnlyGroup', bdw_de.metricgroups)
        self.assertNotIn('TopdownL2', bdw_de.metricgroups)
        self.assertNotIn('tma_L2_group', bdw_de.metricgroups)
        self.assertNotIn('tma_available_metric_group', bdw_de.metricgroups)
        self.assertNotIn('tma_issueDmrOnly', bdw_de.metricgroups)
        self.assertNotIn('DroppedGroup', bdw_de.metricgroups)
        self.assertNotIn('tma_issueDropped', bdw_de.metricgroups)
