# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

import io
import json
import tempfile
import unittest
import sys
from pathlib import Path

# Add create_perf_json.py directory to the path before importing.
_script_dir = Path(__file__).resolve().parent
sys.path.append(str(_script_dir.parent))

from create_perf_json import Model, PerfmonJsonEvent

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

    def test_event_encoding_umask_ext_and_zero_filtering(self):
        """UMaskExt uses integer shift, DMR CXLCM maps to port_en, zero masks drop."""
        # Single-digit UMask + UMaskExt must shift by 8 bits (not string-concat to 0x14).
        ev = PerfmonJsonEvent('GNR', None, {
            'EventName': 'UNC_B2CMI_TEST',
            'Unit': 'B2CMI',
            'EventCode': '0x24',
            'UMask': '0x4',
            'UMaskExt': '0x00000001',
            'PortMask': '0x0000',
            'FCMask': '0x000',
            'Counter': '0,1,2,3',
            'BriefDescription': 'Test event',
        }, False).to_perf_json()
        self.assertEqual(ev['UMask'], '0x104')
        self.assertNotIn('PortMask', ev)
        self.assertNotIn('FCMask', ev)

        # Zero base UMask with non-zero UMaskExt preserves UMaskExt << 8.
        ev_zero_base = PerfmonJsonEvent('DMR', 'cpu', {
            'EventName': 'ITLB_MISSES.STLB_HIT_2M',
            'EventCode': '0x11',
            'UMask': '0x00',
            'UMaskExt': '0x01',
            'Counter': '0,1,2,3',
            'BriefDescription': 'Test umask2 event',
        }, False).to_perf_json()
        self.assertEqual(ev_zero_base['UMask'], '0x100')

        # Uppercase 0X00 UMaskExt is treated as zero; uppercase 0X prefix normalized.
        ev_upper = PerfmonJsonEvent('LNL', 'cpu_core', {
            'EventName': 'UOPS_DISPATCHED.SHIFT',
            'EventCode': '0XB7',
            'UMask': '0x10',
            'UMaskExt': '0X00',
            'Counter': '0,1,2,3',
            'BriefDescription': 'Test uppercase hex',
        }, False).to_perf_json()
        self.assertEqual(ev_upper['EventCode'], '0xB7')
        self.assertEqual(ev_upper['UMask'], '0x10')

        # DMR CXLCM uses 8-bit umask + 4-bit port_en (not extended umask).
        ev_cxlcm = PerfmonJsonEvent('DMR', None, {
            'EventName': 'UNC_CXLCM_RX_PACK_BUF_INSERTS.MEM_DATA',
            'Unit': 'CXLCM',
            'EventCode': '0x10',
            'UMask': '0x10',
            'UMaskExt': '0x0000000F',
            'Counter': '0,1,2,3',
            'BriefDescription': 'CXLCM test',
        }, False).to_perf_json()
        self.assertEqual(ev_cxlcm['UMask'], '0x10')
        self.assertEqual(ev_cxlcm['Filter'], 'port_en=0xf')

    def test_event_encoding_extsel_units_and_pdist(self):
        """ExtSel emitted only on QPI, PMU units match drivers, PDIST=0 skipped on non-PEBS."""
        # QPI emits ExtSel; PCU drops it.
        qpi = PerfmonJsonEvent('BDX', None, {
            'EventName': 'UNC_Q_CTO_COUNT',
            'Unit': 'QPI LL',
            'EventCode': '0x38',
            'ExtSel': '1',
            'Counter': '0,1,2,3',
            'BriefDescription': 'QPI event',
        }, False).to_perf_json()
        self.assertEqual(qpi['Unit'], 'QPI')
        self.assertEqual(qpi['ExtSel'], '1')

        pcu = PerfmonJsonEvent('JKT', None, {
            'EventName': 'UNC_P_CORE0_TRANSITION_CYCLES',
            'Unit': 'PCU',
            'EventCode': '0x3',
            'ExtSel': '1',
            'Counter': '0,1,2,3',
            'BriefDescription': 'PCU event',
        }, False).to_perf_json()
        self.assertNotIn('ExtSel', pcu)

        # Kernel PMU unit name fixups.
        for short, src_unit, expected_unit in [
            ('MTL', 'HAC_CBO', 'HAC_CBOX'),
            ('ARL', 'HAC_CBO', 'HAC_CBOX'),
            ('KNL', 'iMC_DCLK', 'iMC'),
            ('GNR', 'MDF', 'MDF_SBO'),
            ('SRF', 'MDF', 'MDF_SBO'),
            ('SPR', 'MDF', 'MDF'),
            ('DMR', 'SBO', 'sbo'),
        ]:
            ev = PerfmonJsonEvent(short, None, {
                'EventName': 'UNC_TEST_EVENT',
                'Unit': src_unit,
                'EventCode': '0x01',
                'Counter': '0,1',
                'BriefDescription': 'Unit test',
            }, False).to_perf_json()
            self.assertEqual(ev['Unit'], expected_unit, f'{short} {src_unit}')

        # PDISTCounter='0' omitted on non-PEBS events, kept on Precise/PEBS events.
        non_pebs = PerfmonJsonEvent('SPR', 'cpu', {
            'EventName': 'OCR.TEST',
            'EventCode': '0x2A',
            'UMask': '0x01',
            'Precise': '0',
            'PDISTCounter': '0',
            'Counter': '0,1,2,3',
            'BriefDescription': 'Non-PEBS OCR',
            'PublicDescription': 'Non-PEBS OCR event.',
        }, False).to_perf_json()
        self.assertNotIn('PDIST', non_pebs.get('PublicDescription', ''))

        pebs_ev = PerfmonJsonEvent('SPR', 'cpu', {
            'EventName': 'BR_INST_RETIRED.ALL_BRANCHES',
            'EventCode': '0xC4',
            'Precise': '1',
            'PDISTCounter': '0',
            'Counter': '0,1,2,3',
            'BriefDescription': 'PEBS branch',
            'PublicDescription': 'PEBS branch event.',
        }, False).to_perf_json()
        self.assertIn('Available PDIST counters: 0', pebs_ev['PublicDescription'])

    def test_pdist_counters_limited_to_event_counters(self):
        """PDIST counters outside the event's Counter list aren't advertised."""
        def pdist_desc(counter, pdist):
            return PerfmonJsonEvent('MTL', 'cpu_core', {
                'EventName': 'MEM_TRANS_RETIRED.LOAD_LATENCY_GT_4',
                'EventCode': '0xCD',
                'UMask': '0x01',
                'Precise': '1',
                'PDISTCounter': pdist,
                'Counter': counter,
                'BriefDescription': 'Load latency',
                'PublicDescription': 'Load latency event.',
            }, False).to_perf_json().get('PublicDescription', '')

        # Counter 0 is excluded (glc constraint 0xfe), so PDIST 0 is dropped.
        self.assertNotIn('PDIST', pdist_desc('1,2,3,4,5,6,7', '0'))
        self.assertNotIn('PDIST', pdist_desc('2,3,4,5,6,7,8,9', '0,1'))
        self.assertIn('Available PDIST counters: 1', pdist_desc('1,2,3', '0,1'))
        self.assertIn('Available PDIST counters: 0,1', pdist_desc('0,1,2,3', '0,1'))
        # Fixed counter PDIST indices (>= 32) are kept.
        fixed = PerfmonJsonEvent('SPR', 'cpu', {
            'EventName': 'INST_RETIRED.PREC_DIST',
            'EventCode': '0x00',
            'UMask': '0x01',
            'Precise': '1',
            'PDISTCounter': '32',
            'Counter': 'Fixed counter 0',
            'BriefDescription': 'Precise instructions',
            'PublicDescription': 'Precise instructions retired.',
        }, False).to_perf_json()
        self.assertIn('Available PDIST counters: 32', fixed['PublicDescription'])

    def test_cstate_and_count_counters(self):
        """cstate_json matches cstate.c (including module cstates) and count_counters stores strings."""
        for short in ('SRF', 'CWF', 'DMR'):
            m = Model(short, short.lower(), 'v1', {'GenuineIntel-6-AF'}, {})
            cstates = m.cstate_json()
            self.assertEqual(
                [x['MetricName'] for x in cstates],
                ['C1_Core_Residency', 'C6_Core_Residency',
                 'C2_Pkg_Residency', 'C6_Pkg_Residency', 'C6_Module_Residency'],
            )
            self.assertEqual(
                cstates[-1]['MetricExpr'],
                r'cstate_module@c6\-residency@ / TSC',
            )
        grr = Model('GRR', 'grandridge', 'v1', {'GenuineIntel-6-B6'}, {})
        self.assertEqual(
            [m['MetricName'] for m in grr.cstate_json()],
            ['C1_Core_Residency', 'C6_Core_Residency', 'C6_Module_Residency'],
        )
        ptl = Model('PTL', 'pantherlake', 'v1', {'GenuineIntel-6-CC'}, {})
        self.assertEqual(
            [x['MetricName'] for x in ptl.cstate_json()],
            ['C1_Core_Residency', 'C6_Core_Residency', 'C7_Core_Residency',
             'C2_Pkg_Residency', 'C6_Pkg_Residency', 'C10_Pkg_Residency'],
        )
        nvl = Model('NVL', 'novalake', 'v1', {'GenuineIntel-18-1'}, {})
        self.assertEqual(
            [x['MetricName'] for x in nvl.cstate_json()],
            ['C1_Core_Residency', 'C6_Core_Residency', 'C7_Core_Residency',
             'C2_Pkg_Residency', 'C6_Pkg_Residency', 'C10_Pkg_Residency',
             'C6_Module_Residency'],
        )
        for short in ('NHM-EP', 'WSM-EX'):
            m = Model(short, short.lower(), 'v1', {'GenuineIntel-6-1A'}, {})
            self.assertEqual(
                [x['MetricName'] for x in m.cstate_json()],
                ['C3_Core_Residency', 'C6_Core_Residency',
                 'C3_Pkg_Residency', 'C6_Pkg_Residency', 'C7_Pkg_Residency'],
            )
        for short in ('GLP', 'EHL'):
            m = Model(short, short.lower(), 'v1', {'GenuineIntel-6-96'}, {})
            self.assertEqual(
                [x['MetricName'] for x in m.cstate_json()],
                ['C1_Core_Residency', 'C3_Core_Residency', 'C6_Core_Residency',
                 'C2_Pkg_Residency', 'C3_Pkg_Residency', 'C6_Pkg_Residency', 'C10_Pkg_Residency'],
            )

        ev = PerfmonJsonEvent('SPR', 'cpu', {
            'EventName': 'TEST.EVENT',
            'EventCode': '0x01',
            'Counter': '0,1,2,3',
            'BriefDescription': 'Test',
        }, False)
        grr.count_counters('core', [ev])
        self.assertIsInstance(grr.unit_counters['core']['CountersNumGeneric'], str)
        self.assertEqual(grr.unit_counters['core']['CountersNumGeneric'], '4')

    def test_uncore_csv_rewriting(self):
        """Uncore CSV fixes _H_/_C_->_CHA_, case-insensitive lookup, and ch_mask dedup."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            uncore_json = tmp / 'uncore.json'
            uncore_json.write_text(json.dumps({'Events': [
                {
                    'EventName': 'UNC_CHA_CLOCKTICKS',
                    'Unit': 'CHA',
                    'EventCode': '0x00',
                    'Counter': '0,1,2,3',
                    'BriefDescription': 'Original CHA clockticks',
                },
                {
                    'EventName': 'UNC_UPI_TxL_FLITS.ALL_DATA',
                    'Unit': 'UPI LL',
                    'EventCode': '0x02',
                    'UMask': '0x03',
                    'Counter': '0,1,2,3',
                    'BriefDescription': 'UPI flits',
                },
                {
                    'EventName': 'UNC_IIO_DATA_REQ_OF_CPU.MEM_READ.PART0',
                    'Unit': 'IIO',
                    'EventCode': '0x83',
                    'UMask': '0x04',
                    'PortMask': '0x01',
                    'FCMask': '0x07',
                    'Counter': '0,1,2,3',
                    'BriefDescription': 'IIO read',
                },
            ]}))
            uncore_csv = tmp / 'uncore.csv'
            uncore_csv.write_text('\n'.join([
                'name,new_name,description,filter,scale,formula',
                'UNC_C_CLOCKTICKS,,Updated CHA clockticks,,,',
                'UNC_UPI_TxL_FLITS.ALL_DATA,UPI_DATA_BANDWIDTH_TX,UPI TX data,:u0xf,8,',
                'UNC_IIO_DATA_REQ_OF_CPU.MEM_READ.PART0,LLC_MISSES.PCIE_READ,PCIe read,ch_mask=0x1f,,',
            ]) + '\n')

            model = Model('SKX', 'skylakex', 'v1', {'GenuineIntel-6-55'}, {
                'uncore': uncore_json,
                'uncore csv': uncore_csv,
            })
            outdir = tmp / 'out'
            outdir.mkdir()
            model.to_perf_json(outdir)

            cache_evs = {e['EventName']: e for e in json.loads((outdir / 'uncore-cache.json').read_text())}
            self.assertEqual(cache_evs['UNC_CHA_CLOCKTICKS']['BriefDescription'], 'Updated CHA clockticks')

            inter_evs = {e['EventName']: e for e in json.loads((outdir / 'uncore-interconnect.json').read_text())}
            self.assertIn('UPI_DATA_BANDWIDTH_TX', inter_evs)
            self.assertEqual(inter_evs['UPI_DATA_BANDWIDTH_TX']['UMask'], '0xf')
            self.assertEqual(inter_evs['UPI_DATA_BANDWIDTH_TX']['ScaleUnit'], '8Bytes')

            io_evs = {e['EventName']: e for e in json.loads((outdir / 'uncore-io.json').read_text())}
            self.assertIn('LLC_MISSES.PCIE_READ', io_evs)
            self.assertEqual(io_evs['LLC_MISSES.PCIE_READ']['Filter'], 'ch_mask=0x1f')
            self.assertNotIn('PortMask', io_evs['LLC_MISSES.PCIE_READ'])

    def test_extract_pebs_formula_in_select(self):
        """$PEBS inside if/else (Select) branches is rewritten to :R."""
        self.assertEqual(
            Model.extract_pebs_formula('0 if #DS else EVENT.A*$PEBS / CLKS'),
            '(0 if #DS else EVENT.A * EVENT.A:R / CLKS)',
        )
        self.assertEqual(
            Model.extract_pebs_formula('EVENT.A*$PEBS if #DS else EVENT.B*min($PEBS, 4)'),
            '(EVENT.A * EVENT.A:R if #DS else EVENT.B * min(EVENT.B:R, 4))',
        )

    def test_metric_translation_modifiers_and_hybrid_isolation(self):
        """Verify MTL/LNL threshold, eq1, hybrid event isolation, and escaped TSC."""
        # MTL uses threshold=1 for UNC_ARB_DAT_OCCUPANCY.RD:c1, and ARL/LNL/DMR keep eq=0x1.
        csv_data = '\n'.join([
            'TMA,Version,5.0-full,,,,,,,,,,,',
            'Key,Level1,DMR,LNL/ARL,MTL,ADL/RPL,TGL,RKL,ICL,Metric Description,Metric Group,Locate-with,Threshold',
            'BE/Mem,Arb_Test,#NA,UNC_ARB_DAT_OCCUPANCY.RD:c1,UNC_ARB_DAT_OCCUPANCY.RD:c1,UNC_ARB_DAT_OCCUPANCY.RD:c1,,,,Arb test.,,,> 0.1',
            'FE,Mite_Test,IDQ.MITE_UOPS:c10:i1:eq1,IDQ.MITE_UOPS:c8:i1:eq1,#NA,#NA,,,,Mite test.,,,> 0.1',
            'FE,Dec_Test,INST_DECODED.DECODERS:c1:eq1,#NA,#NA,#NA,,,,Decoder eq test.,,,(> 0.7 | Heavy_Operations)',
        ]) + '\n'
        core_ev = lambda name, unit: PerfmonJsonEvent('LNL', unit, {
            'EventName': name, 'EventCode': '0x01', 'Counter': '0,1', 'BriefDescription': name
        }, False)
        unc_ev = PerfmonJsonEvent('LNL', None, {
            'EventName': 'UNC_ARB_DAT_OCCUPANCY.RD', 'Unit': 'ARB', 'EventCode': '0x80',
            'UMask': '0x01', 'Counter': '0,1', 'BriefDescription': 'ARB'
        }, False)

        mtl = Model('MTL', 'meteorlake', 'v1', {'GenuineIntel-6-AA'}, {})
        mtl_formulas = []
        mtl.extract_tma_metrics(io.StringIO(csv_data), 'cpu_core', {
            'UNC_ARB_DAT_OCCUPANCY.RD': unc_ev,
        }, mtl_formulas)
        self.assertEqual(
            {m['MetricName']: m['MetricExpr'] for m in mtl_formulas}['tma_arb_test'],
            r'UNC_ARB_DAT_OCCUPANCY.RD@threshold\=1@',
        )

        adl = Model('ADL', 'alderlake', 'v1', {'GenuineIntel-6-97'}, {})
        adl_formulas = []
        adl.extract_tma_metrics(io.StringIO(csv_data), 'cpu_core', {
            'UNC_ARB_DAT_OCCUPANCY.RD': unc_ev,
        }, adl_formulas)
        self.assertEqual(
            {m['MetricName']: m['MetricExpr'] for m in adl_formulas}['tma_arb_test'],
            r'UNC_ARB_DAT_OCCUPANCY.RD@cmask\=1@',
        )

        lnl = Model('LNL', 'lunarlake', 'v1', {'GenuineIntel-6-BD'}, {})
        lnl_formulas = []
        lnl.extract_tma_metrics(io.StringIO(csv_data), 'cpu_core', {
            'UNC_ARB_DAT_OCCUPANCY.RD': unc_ev,
            'IDQ.MITE_UOPS': core_ev('IDQ.MITE_UOPS', 'cpu_core'),
        }, lnl_formulas)
        lnl_by_name = {m['MetricName']: m['MetricExpr'] for m in lnl_formulas}
        self.assertEqual(lnl_by_name['tma_arb_test'], r'UNC_ARB_DAT_OCCUPANCY.RD@threshold\=1@')
        self.assertEqual(lnl_by_name['tma_mite_test'], r'cpu_core@IDQ.MITE_UOPS\,cmask\=0x8\,inv\=0x1\,eq\=0x1@')

        dmr = Model('DMR', 'diamondrapids', 'v1', {'GenuineIntel-19-1'}, {})
        dmr_formulas = []
        dmr.extract_tma_metrics(io.StringIO(csv_data), 'cpu', {
            'IDQ.MITE_UOPS': core_ev('IDQ.MITE_UOPS', 'cpu'),
            'INST_DECODED.DECODERS': core_ev('INST_DECODED.DECODERS', 'cpu'),
        }, dmr_formulas)
        dmr_by_name = {m['MetricName']: m['MetricExpr'] for m in dmr_formulas}
        self.assertEqual(dmr_by_name['tma_mite_test'], r'cpu@IDQ.MITE_UOPS\,cmask\=0xa\,inv\=0x1\,eq\=0x1@')
        self.assertEqual(dmr_by_name['tma_dec_test'], r'cpu@INST_DECODED.DECODERS\,cmask\=1\,eq\=1@')

    def test_hybrid_tsc_escaping_and_pmu_isolation(self):
        """Hybrid TSC uses escaped \\= and core/atom events do not leak across PMUs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            core_json = tmp / 'core.json'
            atom_json = tmp / 'atom.json'
            tma_csv = tmp / 'tma.csv'
            core_json.write_text(json.dumps({'Events': [
                {'EventName': 'CPU_CLK_UNHALTED.THREAD', 'EventCode': '0x3c', 'Counter': '0,1', 'BriefDescription': 'clk'},
                {'EventName': 'FOO', 'EventCode': '0x10', 'Counter': '0,1', 'BriefDescription': 'short name'},
                {'EventName': 'FOO.BAR', 'EventCode': '0x11', 'Counter': '0,1', 'BriefDescription': 'dotted name'},
            ]}))
            atom_json.write_text(json.dumps({'Events': [
                {'EventName': 'CPU_CLK_UNHALTED.CORE', 'EventCode': '0x3c', 'Counter': '0,1', 'BriefDescription': 'atom clk'},
            ]}))
            tma_csv.write_text('\n'.join([
                'TMA,Version,5.0-full,,,,,,,',
                'Key,Level1,MTL,ADL/RPL,TGL,RKL,ICL,Metric Description,Metric Group,Locate-with,Threshold',
                'FE,Test_Tsc,FOO.BAR / TSC,,,,,,Test TSC metric.,Test,,',
            ]) + '\n')

            model = Model('MTL', 'meteorlake', 'v1', {'GenuineIntel-6-AA'}, {
                'core': core_json,
                'atom': atom_json,
                'tma metrics': tma_csv,
            })
            outdir = tmp / 'out'
            outdir.mkdir()
            model.to_perf_json(outdir)

            metrics = {m['MetricName']: m for m in json.loads((outdir / 'mtl-metrics.json').read_text())}
            self.assertEqual(
                metrics['tma_test_tsc']['MetricExpr'],
                r'cpu_core@FOO.BAR@ / msr@tsc\,cpu\=cpu_core@',
            )
